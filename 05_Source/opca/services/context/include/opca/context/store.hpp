#pragma once
// Index storage: SQLite (WAL) for metadata, chunk text and an embedding cache, plus an HNSW graph
// (hnswlib, inner product on normalised vectors) for nearest-neighbour search.
//
// Files under index.dir:
//   meta.sqlite     repos (indexed commit), files (path -> blob id), chunks, vectors (by input hash)
//   vectors.hnsw    the graph; rebuilt from meta.sqlite when missing, stale or too fragmented
//
// HNSW labels encode the repo: label = repo_rowid << 40 | chunk_id, so a search filters by repo
// inside the graph walk (per-user repository access) without a side table.
// Vectors are cached by the SHA-256 of the embedding input, so an unchanged chunk in a changed file,
// a moved file or a re-index never calls the embedding model again.

#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <shared_mutex>
#include <string>
#include <vector>

struct sqlite3;

namespace hnswlib {
template <typename T>
class HierarchicalNSW;
class InnerProductSpace;
}  // namespace hnswlib

namespace opca::context {

struct StoredChunk {
    int64_t id = 0;
    std::string repo;
    std::string path;
    int start_line = 0;
    int end_line = 0;
    std::string symbol;
    std::string kind;
    std::string text;
    int tokens = 0;
};

struct NewChunk {
    int start_line = 0;
    int end_line = 0;
    std::string symbol;
    std::string kind;
    std::string text;
    int tokens = 0;
    std::string hash;           // SHA-256 of the embedding input
    std::vector<float> vector;  // normalised
};

struct Hit {
    StoredChunk chunk;
    float score = 0;  // cosine similarity
};

struct StoreStats {
    size_t chunks = 0;
    size_t files = 0;
    size_t vectors = 0;
    size_t graph_elements = 0;
    size_t graph_deleted = 0;
    int dims = 0;
};

class Store {
public:
    // Opens or creates the store. `embedder_signature` identifies the embedding model and its
    // dimensions; when it differs from the stored one, every chunk and vector is dropped (vectors of
    // different models are not comparable) and the repos re-index from scratch.
    Store(const std::string& dir, const std::string& embedder_signature, int dims);
    ~Store();
    Store(const Store&) = delete;
    Store& operator=(const Store&) = delete;

    int dims() const { return dims_; }

    std::string repo_commit(const std::string& repo);
    void set_repo_commit(const std::string& repo, const std::string& commit);
    std::vector<std::string> repos();
    void remove_repo(const std::string& repo);

    std::map<std::string, std::string> file_blobs(const std::string& repo);  // path -> blob id
    std::optional<std::vector<float>> cached_vector(const std::string& hash);

    // Replaces a file's chunks in one transaction (and in the graph).
    void replace_file(const std::string& repo, const std::string& path, const std::string& blob, const std::vector<NewChunk>& chunks);
    void remove_file(const std::string& repo, const std::string& path);

    // Nearest chunks among `repos` (empty set: none). Thread-safe against concurrent writes.
    std::vector<Hit> search(const std::vector<float>& query, size_t k, const std::set<std::string>& repos);

    // Writes the graph to disk (atomically). Called after an indexing pass.
    void save();
    // Rebuilds the graph from SQLite when more than `ratio` of its elements are deleted.
    bool maybe_compact(double ratio);
    void rebuild();

    StoreStats stats();

private:
    void open_db();
    void exec(const char* sql);
    int64_t repo_id(const std::string& repo, bool create);
    void ensure_capacity(size_t extra);
    void add_to_graph(int64_t label, const float* v);

    std::string dir_;
    int dims_;
    sqlite3* db_ = nullptr;       // writer (indexer thread)
    sqlite3* reader_ = nullptr;   // searches
    std::mutex write_mutex_;
    std::mutex read_mutex_;
    std::unique_ptr<hnswlib::InnerProductSpace> space_;
    std::unique_ptr<hnswlib::HierarchicalNSW<float>> graph_;
    mutable std::shared_mutex graph_mutex_;
    bool dirty_ = false;
};

// SHA-256 of an embedding input, as stored.
std::string embedding_hash(const std::string& input);

}  // namespace opca::context
