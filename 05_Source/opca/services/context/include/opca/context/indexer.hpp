#pragma once
// Incremental indexing. Every index.refresh_interval_s (or on request) each repository's current
// revision is compared with the last indexed one; when it moved, the file list is compared by blob
// id and only added or changed files are read, secret-redacted, chunked and embedded (vectors of
// unchanged chunk text come from the cache), deleted files are removed, then the revision is
// recorded. A failed pass (embedding service down) leaves the recorded revision unchanged, and the
// files that were finished stay finished, so the next pass resumes where it stopped.

#include "opca/common/metrics.hpp"
#include "opca/context/chunker.hpp"
#include "opca/context/config.hpp"
#include "opca/context/embedder.hpp"
#include "opca/context/sources.hpp"
#include "opca/context/store.hpp"

#include <atomic>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace opca::context {

struct RepoStatus {
    std::string name;
    std::string kind;
    std::string state = "pending";  // pending, indexing, ready, error
    std::string revision;           // last indexed
    std::string error;
    int64_t last_run_unix = 0;
    double last_seconds = 0;
    size_t files_changed = 0;  // in the last pass
    size_t files_removed = 0;
    size_t chunks_embedded = 0;  // new vectors computed in the last pass
    size_t chunks_cached = 0;    // vectors reused in the last pass
    size_t secrets_redacted = 0;
};

class Indexer {
public:
    Indexer(const Config& cfg, Store& store, const Chunker& chunker, Embedder& embedder, metrics::Registry& metrics);
    ~Indexer();

    void run_once();  // every repo, now, on the calling thread
    void start();     // background thread: run_once every refresh interval
    void stop();
    void trigger();   // wake the background thread now
    std::vector<RepoStatus> status() const;

private:
    void index_repo(size_t i);
    std::unique_ptr<Source> source_for(const RepoConfig& r) const;

    const Config& cfg_;
    Store& store_;
    const Chunker& chunker_;
    Embedder& embedder_;
    metrics::Registry& metrics_;
    mutable std::mutex status_mutex_;
    std::vector<RepoStatus> status_;
    std::mutex run_mutex_;
    std::thread thread_;
    std::mutex wake_mutex_;
    std::condition_variable wake_;
    bool stopping_ = false;
    bool triggered_ = false;
};

}  // namespace opca::context
