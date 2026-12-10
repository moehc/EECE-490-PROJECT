#include "opca/common/sha256.hpp"
#include "opca/gateway/audit.hpp"
#include "opca/gateway/proxy.hpp"
#include "test_env.hpp"

#include <nlohmann/json.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <filesystem>
#include <set>
#include <sstream>

namespace {

using namespace opca::gateway;
using json = nlohmann::json;
using opca::testing::read_file;
using opca::testing::TempDir;
using opca::testing::write_file;

AuditRecord record(int i) {
    AuditRecord r;
    r.user = "alice";
    r.client_ip = "10.1.2.3";
    r.method = "POST";
    r.endpoint = "chat";
    r.status = 200;
    r.latency_ms = 12.34 + i;
    r.ttft_ms = 3.21;
    r.prompt_tokens = 100 + i;
    r.completion_tokens = 20;
    r.cached_tokens = 64;
    r.backend = "gpu0";
    r.stream = true;
    r.request_id = "req" + std::to_string(i);
    return r;
}

std::vector<std::string> lines_of(const std::string& path) {
    std::istringstream in(read_file(path));
    std::vector<std::string> out;
    std::string l;
    while (std::getline(in, l)) out.push_back(l);
    return out;
}

void write_lines(const std::string& path, const std::vector<std::string>& lines) {
    std::string s;
    for (const auto& l : lines) s += l + "\n";
    write_file(path, s);
}

TEST(Audit, ChainVerifiesAndRecordsHoldOnlyMetadata) {
    TempDir dir;
    const auto path = dir.file("audit.jsonl");
    {
        AuditLog log(path, 1 << 20, false);
        for (int i = 0; i < 5; ++i) log.write(record(i));
        EXPECT_EQ(log.last_seq(), 5u);
    }
    const auto v = verify_audit({path});
    ASSERT_TRUE(v.ok) << v.error;
    EXPECT_EQ(v.records, 5u);
    EXPECT_EQ(v.last_seq, 5u);
    const auto first = json::parse(lines_of(path)[0]);
    EXPECT_EQ(first["prev"], audit_genesis());
    EXPECT_EQ(first["seq"], 1);
    EXPECT_EQ(first["prompt_tokens"], 100);
    EXPECT_EQ(first["latency_ms"], 12.3);
    // The schema has no field that could carry code: everything is listed here.
    const std::set<std::string> allowed = {"ts", "user", "client_ip", "method", "endpoint", "status", "latency_ms",
                                           "ttft_ms", "prompt_tokens", "completion_tokens", "cached_tokens", "backend",
                                           "stream", "degraded", "context_chunks", "request_id", "reason", "seq", "prev", "hash"};
    for (const auto& [k, _] : first.items()) EXPECT_TRUE(allowed.count(k)) << k;
}

TEST(Audit, DetectsEditsDeletionsAndReordering) {
    TempDir dir;
    const auto path = dir.file("audit.jsonl");
    {
        AuditLog log(path, 1 << 20, false);
        for (int i = 0; i < 4; ++i) log.write(record(i));
    }
    const auto good = lines_of(path);

    auto edited = good;
    auto j = json::parse(edited[1]);
    j["completion_tokens"] = 0;  // hide usage
    edited[1] = j.dump();
    write_lines(path, edited);
    auto v = verify_audit({path});
    EXPECT_FALSE(v.ok);
    EXPECT_NE(v.error.find(":2: record was modified"), std::string::npos) << v.error;

    auto deleted = good;
    deleted.erase(deleted.begin() + 2);
    write_lines(path, deleted);
    v = verify_audit({path});
    EXPECT_FALSE(v.ok);
    EXPECT_NE(v.error.find("chain broken"), std::string::npos) << v.error;

    auto swapped = good;
    std::swap(swapped[1], swapped[2]);
    write_lines(path, swapped);
    EXPECT_FALSE(verify_audit({path}).ok);

    // Re-hashing an edited record still breaks the link to the next one.
    auto rehashed = good;
    auto r = json::parse(rehashed[1]);
    r["user"] = "mallory";
    r.erase("hash");
    r["hash"] = opca::sha256_hex(r.dump());
    rehashed[1] = r.dump();
    write_lines(path, rehashed);
    v = verify_audit({path});
    EXPECT_FALSE(v.ok);
    EXPECT_NE(v.error.find(":3: chain broken"), std::string::npos) << v.error;

    write_lines(path, good);
    EXPECT_TRUE(verify_audit({path}).ok);
}

TEST(Audit, ResumesTheChainAfterRestart) {
    TempDir dir;
    const auto path = dir.file("audit.jsonl");
    std::string hash;
    {
        AuditLog log(path, 1 << 20, true);
        log.write(record(0));
        log.write(record(1));
        hash = log.last_hash();
    }
    {
        AuditLog log(path, 1 << 20, false);
        EXPECT_EQ(log.last_seq(), 2u);
        EXPECT_EQ(log.last_hash(), hash);
        log.write(record(2));
    }
    const auto v = verify_audit({path});
    ASSERT_TRUE(v.ok) << v.error;
    EXPECT_EQ(v.records, 3u);
}

TEST(Audit, RotationKeepsOneChain) {
    TempDir dir;
    const auto path = dir.file("audit.jsonl");
    {
        AuditLog log(path, 4096, false);  // ~10 records per file
        for (int i = 0; i < 40; ++i) log.write(record(i));
    }
    std::vector<std::string> files;
    for (const auto& e : std::filesystem::directory_iterator(dir.path())) {
        const auto name = e.path().filename().string();
        if (name.rfind("audit.jsonl.", 0) == 0) files.push_back(e.path().string());
    }
    std::sort(files.begin(), files.end());
    ASSERT_GE(files.size(), 3u);
    files.push_back(path);
    const auto v = verify_audit(files);
    ASSERT_TRUE(v.ok) << v.error;
    EXPECT_EQ(v.records, 40u);
    // A live file on its own is a verifiable suffix of the chain.
    EXPECT_TRUE(verify_audit({path}).ok);
    // Dropping a rotated file in the middle is detected.
    auto gap = files;
    gap.erase(gap.begin() + 1);
    EXPECT_FALSE(verify_audit(gap).ok);
    // After a restart with an empty live file the chain continues from the newest rotated file.
    std::filesystem::rename(path, dir.file("moved.jsonl"));
    {
        AuditLog log(path, 4096, false);
        EXPECT_EQ(log.last_seq(), json::parse(lines_of(files[files.size() - 2]).back())["seq"].get<uint64_t>());
    }
}

TEST(Audit, RefusesToStartOnATornOrForgedTail) {
    TempDir dir;
    const auto path = dir.file("audit.jsonl");
    {
        AuditLog log(path, 1 << 20, false);
        log.write(record(0));
    }
    write_file(path, read_file(path) + "{\"seq\":2,\"prev\":\"x\"");  // crash mid-write
    EXPECT_THROW(AuditLog(path, 1 << 20, false), std::runtime_error);
    EXPECT_FALSE(verify_audit({path}).ok);
    write_file(path, "{\"seq\":9,\"prev\":\"x\",\"hash\":\"y\"}\n");
    EXPECT_THROW(AuditLog(path, 1 << 20, false), std::runtime_error);
}

TEST(Usage, ReadsOpenAiUsageTimingsAndInfillFields) {
    Usage a;
    a.absorb(json::parse(R"({"usage":{"prompt_tokens":120,"completion_tokens":7,"prompt_tokens_details":{"cached_tokens":96}}})"));
    EXPECT_EQ(a.prompt, 120);
    EXPECT_EQ(a.completion, 7);
    EXPECT_EQ(a.cached, 96);

    Usage b;
    b.absorb(json::parse(R"({"choices":[],"timings":{"prompt_n":24,"cache_n":96,"predicted_n":16}})"));
    EXPECT_EQ(b.prompt, 120);
    EXPECT_EQ(b.cached, 96);
    EXPECT_EQ(b.completion, 16);

    Usage c;
    c.absorb(json::parse(R"({"content":"x","tokens_predicted":8,"tokens_evaluated":300,"tokens_cached":256})"));
    EXPECT_EQ(c.completion, 8);
    EXPECT_EQ(c.prompt, 300);
    EXPECT_EQ(c.cached, 256);

    Usage d;
    d.absorb(json::parse("[1,2]"));
    EXPECT_EQ(d.prompt, -1);
}

TEST(Usage, FindsCountsInAStreamSplitAnywhere) {
    const std::string stream =
        "data: {\"choices\":[{\"delta\":{\"content\":\"usage\"}}]}\n\n"
        "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}],\"timings\":{\"prompt_n\":10,\"cache_n\":5,\"predicted_n\":3}}\n\n"
        "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":15,\"completion_tokens\":3}}\n\n"
        "data: [DONE]\n\n";
    for (size_t step : {1u, 7u, 64u, 4096u}) {
        StreamUsage s;
        for (size_t i = 0; i < stream.size(); i += step) s.feed(std::string_view(stream).substr(i, step));
        EXPECT_EQ(s.usage().prompt, 15) << step;
        EXPECT_EQ(s.usage().completion, 3) << step;
        EXPECT_EQ(s.usage().cached, 5) << step;
    }
}

}  // namespace
