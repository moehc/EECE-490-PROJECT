#include "opca/gateway/audit.hpp"

#include "opca/common/log.hpp"
#include "opca/common/sha256.hpp"

#include <nlohmann/json.hpp>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <stdexcept>

namespace opca::gateway {

namespace {

using json = nlohmann::json;

constexpr uint64_t kAnchorEvery = 1000;

std::string utc_now_iso() {
    const auto now = std::chrono::system_clock::now();
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count();
    const std::time_t secs = static_cast<std::time_t>(ms / 1000);
    std::tm tm{};
    gmtime_r(&secs, &tm);
    char buf[64];
    std::snprintf(buf, sizeof buf, "%04d-%02d-%02dT%02d:%02d:%02d.%03dZ", tm.tm_year + 1900, tm.tm_mon + 1, tm.tm_mday,
                  tm.tm_hour, tm.tm_min, tm.tm_sec, static_cast<int>(ms % 1000));
    return buf;
}

double round1(double v) { return std::round(v * 10.0) / 10.0; }

// nlohmann::json objects keep keys sorted, so dump() is canonical.
std::string record_hash(const json& record_without_hash) { return sha256_hex(record_without_hash.dump()); }

std::string last_line_of(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return {};
    in.seekg(0, std::ios::end);
    const std::streamoff size = in.tellg();
    if (size <= 0) return {};
    // Records are small; read the tail.
    const std::streamoff window = std::min<std::streamoff>(size, 64 * 1024);
    in.seekg(size - window);
    std::string tail(static_cast<size_t>(window), '\0');
    in.read(tail.data(), window);
    if (tail.back() != '\n') throw std::runtime_error("audit log " + path + " ends with a torn record");
    tail.pop_back();
    const auto nl = tail.rfind('\n');
    return nl == std::string::npos ? tail : tail.substr(nl + 1);
}

void write_all(int fd, const std::string& data) {
    size_t off = 0;
    while (off < data.size()) {
        const ssize_t n = ::write(fd, data.data() + off, data.size() - off);
        if (n < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error(std::string("audit log write failed: ") + std::strerror(errno));
        }
        off += static_cast<size_t>(n);
    }
}

// The newest rotated file (<path>.<12 digits>), or "".
std::string newest_rotated(const std::string& path) {
    namespace fs = std::filesystem;
    const fs::path p(path);
    const fs::path dir = p.has_parent_path() ? p.parent_path() : fs::path(".");
    const std::string prefix = p.filename().string() + ".";
    std::string best;
    std::error_code ec;
    for (const auto& e : fs::directory_iterator(dir, ec)) {
        const std::string name = e.path().filename().string();
        if (name.size() != prefix.size() + 12 || name.rfind(prefix, 0) != 0) continue;
        if (name.find_first_not_of("0123456789", prefix.size()) != std::string::npos) continue;
        if (name > best) best = name;
    }
    return best.empty() ? std::string() : (dir / best).string();
}

}  // namespace

const std::string& audit_genesis() {
    static const std::string g(64, '0');
    return g;
}

AuditLog::AuditLog(std::string path, size_t max_bytes, bool fsync_each)
    : path_(std::move(path)), max_bytes_(max_bytes), fsync_(fsync_each), hash_(audit_genesis()) {
    std::string last = last_line_of(path_);
    if (last.empty()) {
        // A fresh live file after a rotation (or a crash right after one): continue from the newest rotated file.
        const std::string rotated = newest_rotated(path_);
        if (!rotated.empty()) last = last_line_of(rotated);
    }
    if (!last.empty()) {
        json j;
        try {
            j = json::parse(last);
            seq_ = j.at("seq").get<uint64_t>();
            hash_ = j.at("hash").get<std::string>();
            json body = j;
            body.erase("hash");
            if (record_hash(body) != hash_) throw std::runtime_error("hash mismatch");
        } catch (const std::exception& e) {
            throw std::runtime_error("the last record of audit log " + path_ + " is invalid (" + e.what() +
                                     "); verify it with --verify-audit and move it aside");
        }
    }
    open_file();
    OPCA_LOG_WARN("audit", "anchor path=%s seq=%llu hash=%s", path_.c_str(), static_cast<unsigned long long>(seq_),
                  hash_.c_str());
}

AuditLog::~AuditLog() {
    std::lock_guard lock(mutex_);
    if (fd_ >= 0) {
        ::fsync(fd_);
        ::close(fd_);
        OPCA_LOG_WARN("audit", "anchor path=%s seq=%llu hash=%s", path_.c_str(), static_cast<unsigned long long>(seq_),
                      hash_.c_str());
    }
}

void AuditLog::open_file() {
    fd_ = ::open(path_.c_str(), O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0640);
    if (fd_ < 0) throw std::runtime_error("cannot open audit log " + path_ + ": " + std::strerror(errno));
    struct stat st{};
    size_ = ::fstat(fd_, &st) == 0 ? static_cast<size_t>(st.st_size) : 0;
}

void AuditLog::rotate() {
    ::fsync(fd_);
    ::close(fd_);
    fd_ = -1;
    char suffix[32];
    std::snprintf(suffix, sizeof suffix, ".%012llu", static_cast<unsigned long long>(seq_));
    const std::string rotated = path_ + suffix;
    if (::rename(path_.c_str(), rotated.c_str()) != 0) {
        throw std::runtime_error("cannot rotate audit log to " + rotated + ": " + std::strerror(errno));
    }
    OPCA_LOG_INFO("audit", "rotated to %s (chain continues in %s)", rotated.c_str(), path_.c_str());
    open_file();
}

void AuditLog::write(const AuditRecord& r) {
    json j = {
        {"ts", utc_now_iso()},
        {"user", r.user},
        {"client_ip", r.client_ip},
        {"method", r.method},
        {"endpoint", r.endpoint},
        {"status", r.status},
        {"latency_ms", round1(r.latency_ms)},
        {"stream", r.stream},
        {"request_id", r.request_id},
    };
    if (r.ttft_ms >= 0) j["ttft_ms"] = round1(r.ttft_ms);
    if (r.prompt_tokens >= 0) j["prompt_tokens"] = r.prompt_tokens;
    if (r.completion_tokens >= 0) j["completion_tokens"] = r.completion_tokens;
    if (r.cached_tokens >= 0) j["cached_tokens"] = r.cached_tokens;
    if (!r.backend.empty()) j["backend"] = r.backend;
    if (r.degraded) j["degraded"] = true;
    if (r.context_chunks >= 0) j["context_chunks"] = r.context_chunks;
    if (!r.reason.empty()) j["reason"] = r.reason;

    std::lock_guard lock(mutex_);
    j["seq"] = seq_ + 1;
    j["prev"] = hash_;
    const std::string h = record_hash(j);
    j["hash"] = h;
    const std::string line = j.dump() + "\n";
    if (size_ > 0 && size_ + line.size() > max_bytes_) rotate();
    write_all(fd_, line);
    if (fsync_) ::fsync(fd_);
    size_ += line.size();
    ++seq_;
    hash_ = h;
    if (seq_ % kAnchorEvery == 0) {
        OPCA_LOG_WARN("audit", "anchor path=%s seq=%llu hash=%s", path_.c_str(), static_cast<unsigned long long>(seq_),
                      hash_.c_str());
    }
}

uint64_t AuditLog::last_seq() const {
    std::lock_guard lock(mutex_);
    return seq_;
}

std::string AuditLog::last_hash() const {
    std::lock_guard lock(mutex_);
    return hash_;
}

AuditVerify verify_audit(const std::vector<std::string>& files) {
    AuditVerify v;
    std::string prev;
    uint64_t prev_seq = 0;
    bool first = true;
    for (const auto& path : files) {
        std::ifstream in(path, std::ios::binary);
        if (!in) {
            v.error = "cannot read " + path;
            return v;
        }
        std::string line;
        size_t lineno = 0;
        while (std::getline(in, line)) {
            ++lineno;
            const std::string where = path + ":" + std::to_string(lineno);
            if (in.eof()) {
                v.error = where + ": torn record (no newline)";
                return v;
            }
            json j;
            try {
                j = json::parse(line);
            } catch (const std::exception&) {
                v.error = where + ": not JSON";
                return v;
            }
            if (!j.is_object() || !j.contains("hash") || !j.contains("prev") || !j.contains("seq")) {
                v.error = where + ": missing seq/prev/hash";
                return v;
            }
            const std::string hash = j["hash"].is_string() ? j["hash"].get<std::string>() : std::string();
            const std::string p = j["prev"].is_string() ? j["prev"].get<std::string>() : std::string();
            const uint64_t seq = j["seq"].is_number_unsigned() ? j["seq"].get<uint64_t>() : 0;
            json body = j;
            body.erase("hash");
            if (record_hash(body) != hash) {
                v.error = where + ": record was modified (hash mismatch)";
                return v;
            }
            if (first) {
                v.first_seq = seq;
                // A chain that starts at seq 1 must start at genesis; a later start is a verified suffix.
                if (seq == 1 && p != audit_genesis()) {
                    v.error = where + ": first record does not start at genesis";
                    return v;
                }
                first = false;
            } else {
                if (p != prev) {
                    v.error = where + ": chain broken (prev does not match the previous record's hash)";
                    return v;
                }
                if (seq != prev_seq + 1) {
                    v.error = where + ": sequence jumps from " + std::to_string(prev_seq) + " to " + std::to_string(seq);
                    return v;
                }
            }
            prev = hash;
            prev_seq = seq;
            ++v.records;
        }
    }
    v.ok = true;
    v.last_seq = prev_seq;
    v.last_hash = prev;
    return v;
}

}  // namespace opca::gateway
