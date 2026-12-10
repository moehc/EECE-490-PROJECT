#pragma once
// A review: validate the request, write the files into a private job directory, run the analyzers
// in parallel (built-in rules, secret scanner, clang-tidy, cppcheck, semgrep), merge their findings,
// keep only changed lines when a diff is given, triage with the model, and report as JSON or SARIF.
// Large requests run as jobs; a job's result is visible only to the user who submitted it.

#include "opca/common/metrics.hpp"
#include "opca/review/config.hpp"
#include "opca/review/finding.hpp"
#include "opca/review/rules.hpp"
#include "opca/review/triage.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace opca::review {

struct ReviewRequest {
    std::vector<SourceFile> files;
    std::string diff;                // optional unified diff: report findings on added lines only
    bool llm = true;                 // model triage (when configured)
    std::set<std::string> analyzers; // empty = all enabled ones; names: builtin, secrets, clang-tidy, cppcheck, semgrep
    std::string user;
};

struct RequestError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// Parses and validates a POST /v1/review body. Throws RequestError.
ReviewRequest parse_request(const nlohmann::json& body, const Config& cfg);

// Added line numbers per file in a unified diff ("+++ b/path" names the file).
std::map<std::string, std::set<int>> changed_lines(const std::string& diff);

// Whether a client-supplied relative path is safe to write under a job directory.
bool safe_relative_path(const std::string& path);

class Reviewer {
public:
    Reviewer(const Config& cfg, metrics::Registry& metrics);
    ~Reviewer();

    Report run(const ReviewRequest& req);  // synchronous (waits for a free slot)

    enum class JobState { Queued, Running, Done, Failed };
    struct Job {
        std::string id;
        std::string user;
        JobState state = JobState::Queued;
        Report report;
        std::string error;
        std::chrono::steady_clock::time_point finished{};
    };
    std::string submit(ReviewRequest req);
    std::optional<Job> job(const std::string& id, const std::string& user);

private:
    void expire_jobs();

    const Config& cfg_;
    metrics::Registry& metrics_;
    Triager triager_;
    std::mutex slots_mutex_;
    std::condition_variable slots_cv_;
    int running_ = 0;
    std::mutex jobs_mutex_;
    std::map<std::string, std::shared_ptr<Job>> jobs_;
    struct JobThread {
        std::thread thread;
        std::shared_ptr<std::atomic<bool>> done;
    };
    std::mutex threads_mutex_;
    std::vector<JobThread> job_threads_;
};

const char* job_state_name(Reviewer::JobState s);

}  // namespace opca::review
