// Review end to end: the seeded fixture through every analyzer, diff filtering, model triage with a
// scripted model and with the real opca-inferd, the HTTP API with jobs, and the gateway in front.

#include "opca/common/keys.hpp"
#include "opca/common/process.hpp"
#include "opca/gateway/gateway.hpp"
#include "opca/inferd/engine.hpp"
#include "opca/inferd/server.hpp"
#include "opca/review/review.hpp"
#include "opca/review/server.hpp"
#include "test_env.hpp"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <gtest/gtest.h>

#include <atomic>
#include <filesystem>
#include <map>
#include <set>
#include <sstream>
#include <thread>
#include <sys/stat.h>
#include <unistd.h>

namespace {

using namespace opca;
using namespace opca::review;
using json = nlohmann::json;
using namespace std::chrono_literals;
using opca::testing::TempDir;

std::string fixture(const std::string& name) {
    return opca::testing::read_file(std::string(OPCA_SOURCE_DIR) + "/tests/fixtures/review/" + name);
}

std::map<int, int> seeded(const std::string& text) {
    std::map<int, int> out;
    std::istringstream in(text);
    std::string line;
    for (int n = 1; std::getline(in, line); ++n) {
        const auto p = line.find("SEEDED CWE-");
        if (p != std::string::npos && p + 11 < line.size() && std::isdigit(static_cast<unsigned char>(line[p + 11]))) {
            out[std::stoi(line.substr(p + 11))] = n;
        }
    }
    return out;
}

bool have(const char* p) { return ::access(p, X_OK) == 0; }

Config base_config(const TempDir& dir) {
    Config c;
    c.review.work_dir = dir.file("work");
    c.analyzers.clang_tidy = have("/usr/bin/clang-tidy") ? "/usr/bin/clang-tidy" : "";
    c.analyzers.cppcheck = have("/usr/bin/cppcheck") ? "/usr/bin/cppcheck" : "";
    c.analyzers.git = have("/usr/bin/git") ? "/usr/bin/git" : "";
    return c;
}

ReviewRequest fixture_request() {
    ReviewRequest r;
    r.files = {{"src/vulnerable.cpp", fixture("vulnerable.cpp")}, {"src/safe.cpp", fixture("safe.cpp")},
               {"app/vulnerable.py", fixture("vulnerable.py")}, {"app/safe.py", fixture("safe.py")}};
    r.user = "alice";
    return r;
}

// Acceptance (M5): SQL injection, buffer overflow, hardcoded secret and path traversal are all caught.
void expect_seeded(const Report& rep) {
    for (const auto& [file, name] : {std::pair{"src/vulnerable.cpp", "vulnerable.cpp"}, std::pair{"app/vulnerable.py", "vulnerable.py"}}) {
        for (const auto& [cwe, line] : seeded(fixture(name))) {
            const bool hit = std::any_of(rep.findings.begin(), rep.findings.end(),
                                         [&](const Finding& f) { return f.file == file && f.cwe == cwe && f.line == line; });
            EXPECT_TRUE(hit) << file << ": CWE-" << cwe << " at line " << line << " was not reported";
        }
    }
    for (const auto& f : rep.findings) {
        if (f.file.find("safe") != std::string::npos) {
            EXPECT_TRUE(f.rule.rfind("OPCA-", 0) != 0) << "built-in rule fired on the safe version: " << f.rule << " " << f.file << ":" << f.line;
            EXPECT_LT(f.severity, Severity::High) << f.rule << " " << f.file << ":" << f.line;
        }
    }
}

TEST(ReviewService, SeededVulnerabilitiesAreCaughtByEveryAnalyzerTogether) {
    TempDir dir;
    const Config cfg = base_config(dir);
    metrics::Registry reg;
    Reviewer reviewer(cfg, reg);
    const Report rep = reviewer.run(fixture_request());
    expect_seeded(rep);
    std::map<std::string, std::string> status;
    for (const auto& t : rep.tools) status[t.name] = t.status;
    EXPECT_EQ(status["opca-rules"], "ok");
    EXPECT_EQ(status["opca-secrets"], "ok");
    if (!cfg.analyzers.clang_tidy.empty()) {
        EXPECT_EQ(status["clang-tidy"], "ok");
        // clang-tidy agrees on the strcpy: one merged finding with both tools.
        const auto it = std::find_if(rep.findings.begin(), rep.findings.end(), [](const Finding& f) { return f.cwe == 120; });
        ASSERT_NE(it, rep.findings.end());
        EXPECT_EQ(it->tools.size(), 2u);
        EXPECT_EQ(it->confidence, "high");
    }
    if (!cfg.analyzers.cppcheck.empty()) {
        EXPECT_EQ(status["cppcheck"], "ok");
    }
    EXPECT_EQ(status["semgrep"], "skipped");
    EXPECT_FALSE(std::filesystem::exists(cfg.review.work_dir + "/" + rep.id)) << "job directories are removed";
    // Reports never quote secrets.
    EXPECT_EQ(to_json(rep).dump().find("sk_live_4eC39HqLyjWDarjtT1zdp7dc"), std::string::npos);
    EXPECT_EQ(to_sarif(rep).dump().find("Pr0d-Db-Passw0rd!"), std::string::npos);
}

TEST(ReviewService, AnalyzersRunWithoutNetworkAccess) {
    if (!have("/usr/bin/python3")) GTEST_SKIP();
    TempDir dir;
    Config cfg = base_config(dir);
    // A stand-in "analyzer" that tries to phone home and reports what happened as a finding.
    const std::string fake = dir.file("phone-home");
    opca::testing::write_file(fake, "#!/usr/bin/python3 -I\nimport socket,sys\ntry:\n    socket.create_connection(('127.0.0.1', 9), 1)\n"
                                    "    r = 'connected'\nexcept OSError as e:\n    r = 'blocked-%d' % e.errno\n"
                                    "print('{\"results\":[{\"check_id\":\"' + r + '\",\"path\":\"a.py\",\"start\":{\"line\":1},\"extra\":{}}]}')\n");
    ::chmod(fake.c_str(), 0755);
    cfg.analyzers.semgrep = fake;
    cfg.analyzers.semgrep_rules = dir.path();
    metrics::Registry reg;
    Reviewer reviewer(cfg, reg);
    ReviewRequest req;
    req.files = {{"a.py", "print(1)\n"}};
    req.analyzers = {"semgrep"};
    const Report rep = reviewer.run(req);
    ASSERT_EQ(rep.findings.size(), 1u);
    EXPECT_EQ(rep.findings[0].rule.rfind("semgrep/blocked-", 0), 0u) << rep.findings[0].rule;
}

TEST(ReviewService, DiffKeepsFindingsOnAddedLinesOnly) {
    TempDir dir;
    Config cfg = base_config(dir);
    metrics::Registry reg;
    Reviewer reviewer(cfg, reg);
    ReviewRequest req;
    req.files = {{"src/vulnerable.cpp", fixture("vulnerable.cpp")}};
    req.analyzers = {"builtin", "secrets"};
    const int strcpy_line = seeded(fixture("vulnerable.cpp")).at(120);
    req.diff = "--- a/src/vulnerable.cpp\n+++ b/src/vulnerable.cpp\n@@ -" + std::to_string(strcpy_line) + ",1 +" +
               std::to_string(strcpy_line) + ",1 @@\n-    old\n+    strcpy(buffer, client_name);\n";
    const Report rep = reviewer.run(req);
    ASSERT_EQ(rep.findings.size(), 1u);
    EXPECT_EQ(rep.findings[0].cwe, 120);
}

// ---- model triage ----

struct FakeModel {
    httplib::Server srv;
    std::thread thread;
    int port = 0;
    std::string good_patch;
    std::atomic<int> calls{0};
    std::atomic<bool> grammar_seen{false};
    std::atomic<bool> role_seen{false};
    FakeModel() {
        srv.Post("/v1/chat/completions", [this](const httplib::Request& req, httplib::Response& res) {
            ++calls;
            const json b = json::parse(req.body);
            grammar_seen = b.value("grammar", std::string()).find("verdict") != std::string::npos;
            role_seen = req.get_header_value("X-OPCA-Role") == "review";
            const std::string prompt = b["messages"][1]["content"];
            json answer = {{"verdict", "true_positive"}, {"severity", "high"}, {"explanation", "The name comes from the caller."},
                           {"fix", "Use a prepared statement."}, {"patch", ""}};
            if (prompt.find("OPCA-SQLI") != std::string::npos) answer["patch"] = good_patch;
            else if (prompt.find("OPCA-BUF-UNBOUNDED") != std::string::npos) answer["patch"] = "--- a/src/vulnerable.cpp\n+++ b/src/vulnerable.cpp\n@@ -1 +1 @@\n-nope\n+x\n";
            else if (prompt.find("OPCA-PATH") != std::string::npos) answer["patch"] = "--- a/etc/passwd\n+++ b/etc/passwd\n@@ -1 +1 @@\n-a\n+b\n";
            res.set_content(json{{"choices", {{{"message", {{"role", "assistant"}, {"content", answer.dump()}}}}}}}.dump(), "application/json");
        });
        port = srv.bind_to_any_port("127.0.0.1");
        thread = std::thread([this] { srv.listen_after_bind(); });
        std::this_thread::sleep_for(20ms);
    }
    ~FakeModel() {
        srv.stop();
        thread.join();
    }
};

std::string make_patch(const TempDir& dir, const std::string& rel, const std::string& before, const std::string& after) {
    opca::testing::write_file(dir.file("old"), before);
    opca::testing::write_file(dir.file("new"), after);
    const auto r = proc::run({"/usr/bin/diff", "-u", "--label", "a/" + rel, "--label", "b/" + rel, dir.file("old"), dir.file("new")});
    return r.out;
}

TEST(ReviewTriage, PatchesAreKeptOnlyWhenTheyApplyToTheReviewedFile) {
    if (!have("/usr/bin/git") || !have("/usr/bin/diff")) GTEST_SKIP() << "git and diff are needed";
    TempDir dir;
    FakeModel model;
    const std::string src = fixture("vulnerable.cpp");
    std::string fixed = src;
    const std::string bad = "sqlite3_exec(db, query.c_str(), nullptr, nullptr, &err);";
    fixed.replace(fixed.find(bad), bad.size(), "sqlite3_exec(db, \"SELECT 1\", nullptr, nullptr, &err);");
    model.good_patch = make_patch(dir, "src/vulnerable.cpp", src, fixed);
    ASSERT_NE(model.good_patch.find("@@"), std::string::npos);

    Config cfg = base_config(dir);
    cfg.llm.url = "http://127.0.0.1:" + std::to_string(model.port);
    cfg.llm.parallel = 2;
    metrics::Registry reg;
    Reviewer reviewer(cfg, reg);
    ReviewRequest req;
    req.files = {{"src/vulnerable.cpp", src}};
    req.analyzers = {"builtin", "secrets"};
    const Report rep = reviewer.run(req);
    EXPECT_TRUE(model.grammar_seen.load());
    EXPECT_TRUE(model.role_seen.load());
    EXPECT_EQ(model.calls.load(), static_cast<int>(rep.findings.size()));
    for (const auto& f : rep.findings) {
        ASSERT_TRUE(f.triage.done) << f.rule << ": " << f.triage.error;
        EXPECT_EQ(f.triage.verdict, "true_positive");
        if (f.rule == "OPCA-SQLI") {
            EXPECT_EQ(f.triage.patch, model.good_patch) << "a patch that applies is kept";
        } else {
            EXPECT_TRUE(f.triage.patch.empty()) << f.rule << ": a patch that does not apply, or touches another file, is dropped";
        }
    }
    const json sarif = to_sarif(rep);
    bool patch_in_sarif = false;
    for (const auto& r : sarif["runs"][0]["results"]) patch_in_sarif |= r["properties"].contains("patch");
    EXPECT_TRUE(patch_in_sarif);
}

TEST(ReviewTriage, RealInferenceServiceWithTheGrammar) {
    // The tiny random model cannot judge code, but the request, the grammar and the parsing are real.
    const std::string key = generate_key();
    const inferd::Config icfg = inferd::parse_config(opca::testing::tiny_config_toml({}));
    metrics::Registry ireg;
    inferd::Engine engine(icfg, ireg);
    engine.load();
    engine.start();
    inferd::Server server(icfg, engine, ireg, KeyStore::parse(key_file_line(key, "review", false) + "\n"));
    const int port = server.bind();
    std::thread th([&] { server.serve(); });

    TempDir dir;
    opca::testing::write_file(dir.file("key"), key + "\n");
    Config cfg = base_config(dir);
    cfg.llm.url = "http://127.0.0.1:" + std::to_string(port);
    cfg.llm.api_key_file = dir.file("key");
    cfg.llm.max_tokens = 256;
    cfg.llm.max_findings = 2;
    {
        metrics::Registry reg;
        Reviewer reviewer(cfg, reg);
        ReviewRequest req;
        req.files = {{"src/vulnerable.cpp", fixture("vulnerable.cpp")}};
        req.analyzers = {"builtin"};
        const Report rep = reviewer.run(req);
        ASSERT_GE(rep.findings.size(), 2u);
        int answered = 0;
        for (size_t i = 0; i < rep.findings.size(); ++i) {
            const auto& t = rep.findings[i].triage;
            if (i >= 2) {
                EXPECT_NE(t.error.find("max_findings"), std::string::npos);
                continue;
            }
            // Either a well-formed answer, or (when the random model hits max_tokens) a clear reason.
            if (t.done) {
                ++answered;
                EXPECT_TRUE(t.verdict == "true_positive" || t.verdict == "false_positive" || t.verdict == "uncertain");
            } else {
                EXPECT_FALSE(t.error.empty());
            }
        }
        (void)answered;
    }
    server.stop();
    th.join();
    engine.stop();
}

// ---- HTTP API, jobs and the gateway ----

struct ReviewServer {
    TempDir dir;
    Config cfg;
    metrics::Registry reg;
    std::unique_ptr<Reviewer> reviewer;
    std::unique_ptr<Server> server;
    std::thread thread;
    int port = 0;
    std::string gateway_key = generate_key();
    std::string user_key = generate_key();
    explicit ReviewServer(size_t sync_max = 256u << 10) {
        cfg = base_config(dir);
        cfg.server.port = 0;
        cfg.review.sync_max_bytes = sync_max;
        reviewer = std::make_unique<Reviewer>(cfg, reg);
        server = std::make_unique<Server>(cfg, *reviewer, reg,
                                          KeyStore::parse(key_file_line(gateway_key, "gateway", true) + "\n" +
                                                          key_file_line(user_key, "carol", false) + "\n"));
        port = server->bind();
        thread = std::thread([this] { server->serve(); });
        std::this_thread::sleep_for(20ms);
    }
    ~ReviewServer() {
        server->stop();
        thread.join();
    }
};

json fixture_body() {
    json files = json::array();
    for (const auto& [p, n] : {std::pair{"src/vulnerable.cpp", "vulnerable.cpp"}, std::pair{"app/vulnerable.py", "vulnerable.py"}}) {
        files.push_back({{"path", p}, {"content", fixture(n)}});
    }
    return {{"files", files}, {"options", {{"llm", false}}}};
}

TEST(ReviewHttp, SyncSarifJobsAndOwnership) {
    ReviewServer rs(4096);  // the fixture (~2.4 KB) is synchronous, anything larger becomes a job
    httplib::Client c("127.0.0.1", rs.port);
    c.set_read_timeout(300, 0);
    const httplib::Headers as_alice = {{"Authorization", "Bearer " + rs.gateway_key}, {"X-OPCA-Scope", "alice"}};

    auto r = c.Post("/v1/review", as_alice, fixture_body().dump(), "application/json");
    ASSERT_TRUE(r);
    ASSERT_EQ(r->status, 200) << r->body;
    const auto j = json::parse(r->body);
    EXPECT_EQ(j["object"], "review");
    EXPECT_GE(j["findings"].size(), 6u);

    httplib::Headers sarif_h = as_alice;
    sarif_h.emplace("Accept", "application/sarif+json");
    auto s = c.Post("/v1/review", sarif_h, fixture_body().dump(), "application/json");
    ASSERT_EQ(s->status, 200);
    EXPECT_EQ(s->get_header_value("Content-Type"), "application/sarif+json");
    EXPECT_EQ(json::parse(s->body)["version"], "2.1.0");

    // A larger request becomes a job.
    json big = fixture_body();
    big["files"].push_back({{"path", "src/padding.cpp"}, {"content", std::string(8000, '\n') + "int main() { return 0; }\n"}});
    auto a = c.Post("/v1/review", as_alice, big.dump(), "application/json");
    ASSERT_EQ(a->status, 202) << a->body;
    const std::string id = json::parse(a->body)["id"];
    json done;
    for (int i = 0; i < 600; ++i) {
        auto g = c.Get("/v1/review/jobs/" + id, as_alice);
        ASSERT_EQ(g->status, 200);
        done = json::parse(g->body);
        if (done["status"] == "done") break;
        std::this_thread::sleep_for(50ms);
    }
    ASSERT_EQ(done["status"], "done");
    EXPECT_GE(done["result"]["findings"].size(), 6u);
    auto as_sarif = c.Get("/v1/review/jobs/" + id + "?format=sarif", as_alice);
    EXPECT_EQ(json::parse(as_sarif->body)["version"], "2.1.0");
    // Another developer cannot read it.
    auto other = c.Get("/v1/review/jobs/" + id, httplib::Headers{{"Authorization", "Bearer " + rs.gateway_key}, {"X-OPCA-Scope", "bob"}});
    EXPECT_EQ(other->status, 404);

    EXPECT_EQ(c.Post("/v1/review", fixture_body().dump(), "application/json")->status, 401);
    auto forged = c.Post("/v1/review", httplib::Headers{{"Authorization", "Bearer " + rs.user_key}, {"X-OPCA-Scope", "alice"}},
                         fixture_body().dump(), "application/json");
    EXPECT_EQ(forged->status, 403);
    auto evil = c.Post("/v1/review", as_alice, json{{"files", {{{"path", "../../etc/cron.d/x"}, {"content", "x"}}}}}.dump(), "application/json");
    EXPECT_EQ(evil->status, 400);
    auto rules = c.Get("/v1/review/rules", as_alice);
    EXPECT_GE(json::parse(rules->body)["rules"].size(), 10u);
}

TEST(ReviewGateway, ReviewsThroughTheGateway) {
    ReviewServer rs(4096);
    TempDir dir;
    const std::string user_key = generate_key();
    opca::testing::write_file(dir.file("users.keys"), key_file_line(user_key, "alice", false) + "\n");
    opca::testing::write_file(dir.file("review.key"), rs.gateway_key + "\n");
    std::ostringstream t;
    t << "[server]\nhost = \"127.0.0.1\"\nport = 0\nallow_plaintext = true\nmax_body_bytes = 8388608\n[server.tls]\nenabled = false\n"
      << "[auth]\nkey_file = \"users.keys\"\n[audit]\npath = \"audit.jsonl\"\n"
      << "[[backends]]\nname = \"review\"\nurl = \"http://127.0.0.1:" << rs.port << "\"\nroles = [\"review\"]\napi_key_file = \"review.key\"\n";
    const auto gcfg = gateway::parse_config(t.str(), dir.path());
    metrics::Registry reg;
    gateway::AuditLog audit(gcfg.audit.path, gcfg.audit.max_bytes, false);
    gateway::Router router(gcfg, reg);
    router.check_now();
    gateway::Gateway gw(gcfg, reg, KeyStore::parse(key_file_line(user_key, "alice", false) + "\n"), audit, router);
    const int port = gw.bind();
    std::thread th([&] { gw.serve(); });
    std::this_thread::sleep_for(20ms);

    httplib::Client c("127.0.0.1", port);
    c.set_read_timeout(300, 0);
    c.set_bearer_token_auth(user_key);
    auto r = c.Post("/v1/review?format=sarif", fixture_body().dump(), "application/json");
    ASSERT_TRUE(r);
    ASSERT_EQ(r->status, 200) << r->body;
    const auto sarif = json::parse(r->body);
    ASSERT_EQ(sarif["version"], "2.1.0");
    std::set<std::string> cwes;
    for (const auto& res : sarif["runs"][0]["results"]) {
        if (res["properties"].contains("cwe")) cwes.insert(res["properties"]["cwe"].get<std::string>());
    }
    for (const char* c4 : {"CWE-89", "CWE-120", "CWE-798", "CWE-22"}) EXPECT_TRUE(cwes.count(c4)) << c4;

    json big = fixture_body();
    big["files"].push_back({{"path", "pad.cpp"}, {"content", std::string(8000, '\n')}});
    auto a = c.Post("/v1/review", big.dump(), "application/json");
    ASSERT_EQ(a->status, 202);
    const std::string id = json::parse(a->body)["id"];
    std::string status;
    for (int i = 0; i < 600 && status != "done"; ++i) {
        auto g = c.Get("/v1/review/jobs/" + id);
        ASSERT_TRUE(g);
        ASSERT_EQ(g->status, 200) << g->body;
        status = json::parse(g->body)["status"];
        if (status != "done") std::this_thread::sleep_for(50ms);
    }
    EXPECT_EQ(status, "done");
    const std::string audit_text = opca::testing::read_file(gcfg.audit.path);
    EXPECT_NE(audit_text.find("\"endpoint\":\"review\""), std::string::npos);
    EXPECT_EQ(audit_text.find("sqlite3_exec"), std::string::npos) << "code never reaches the audit log";
    gw.stop();
    th.join();
}

}  // namespace
