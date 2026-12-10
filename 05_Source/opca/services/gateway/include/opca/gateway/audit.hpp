#pragma once
// Tamper-evident audit log: one JSON object per line, each carrying the SHA-256 of the previous
// line ("prev") and of itself ("hash"), so an edited, inserted or deleted record breaks the chain.
// Records hold who, when, which endpoint, outcome, latency and token counts. Never code, prompts
// or completions: there is no field that could carry them.
//
// The file is opened O_APPEND with mode 0640. When it grows past max_bytes it is renamed to
// <path>.<last seq, 12 digits> and a new file continues the chain. On start the chain resumes from
// the last record; a torn or edited tail stops the service (fail closed) until an operator moves
// the file aside. Truncating the tail cannot be detected from the file alone, so the service also
// logs an anchor (seq + hash) to stderr at start, every 1000 records and at shutdown, at warn level so
// it survives log.level = "warn". Ship the service log somewhere the audit file's writer cannot edit.

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace opca::gateway {

struct AuditRecord {
    std::string user;           // "" when unauthenticated
    std::string client_ip;
    std::string method;
    std::string endpoint;       // route name, e.g. "chat"
    int status = 0;
    double latency_ms = 0;
    double ttft_ms = -1;        // first response byte, streams only
    int prompt_tokens = -1;     // -1 when unknown
    int completion_tokens = -1;
    int cached_tokens = -1;
    std::string backend;
    bool stream = false;
    bool degraded = false;      // served by a fallback tier
    int context_chunks = -1;    // repository snippets the context engine added (-1: not asked)
    std::string request_id;
    std::string reason;         // short machine-readable cause for rejections, e.g. "rate_limited:requests"
};

class AuditLog {
public:
    // Opens (or creates) the log and resumes its chain. Throws std::runtime_error.
    AuditLog(std::string path, size_t max_bytes, bool fsync_each);
    ~AuditLog();
    AuditLog(const AuditLog&) = delete;
    AuditLog& operator=(const AuditLog&) = delete;

    void write(const AuditRecord& r);  // thread-safe; throws on I/O failure

    uint64_t last_seq() const;
    std::string last_hash() const;

private:
    void open_file();
    void rotate();

    std::string path_;
    size_t max_bytes_;
    bool fsync_;
    mutable std::mutex mutex_;
    int fd_ = -1;
    size_t size_ = 0;
    uint64_t seq_ = 0;
    std::string hash_;
};

struct AuditVerify {
    bool ok = false;
    uint64_t records = 0;
    uint64_t first_seq = 0;
    uint64_t last_seq = 0;
    std::string last_hash;
    std::string error;  // file:line and what broke
};

// Verifies one or more files that form one chain, oldest first (rotated files, then the live one).
AuditVerify verify_audit(const std::vector<std::string>& files);

// The genesis value of "prev".
const std::string& audit_genesis();

}  // namespace opca::gateway
