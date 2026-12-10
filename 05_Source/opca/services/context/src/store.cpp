#include "opca/context/store.hpp"

#include "opca/common/log.hpp"
#include "opca/common/sha256.hpp"

#include <hnswlib/hnswlib.h>
#include <sqlite3.h>

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <stdexcept>

namespace opca::context {

namespace {

namespace fs = std::filesystem;

constexpr int kRepoShift = 40;
constexpr int64_t kChunkMask = (int64_t{1} << kRepoShift) - 1;
constexpr size_t kM = 16;
constexpr size_t kEfConstruction = 200;
constexpr size_t kEfSearch = 96;

// Prepared statement with RAII finalize.
class Stmt {
public:
    Stmt(sqlite3* db, const char* sql) : db_(db) {
        if (sqlite3_prepare_v2(db, sql, -1, &s_, nullptr) != SQLITE_OK) {
            throw std::runtime_error(std::string("SQLite: ") + sqlite3_errmsg(db) + " in: " + sql);
        }
    }
    ~Stmt() { sqlite3_finalize(s_); }
    Stmt(const Stmt&) = delete;
    Stmt& operator=(const Stmt&) = delete;
    Stmt& bind(int i, const std::string& v) {
        sqlite3_bind_text(s_, i, v.data(), static_cast<int>(v.size()), SQLITE_TRANSIENT);
        return *this;
    }
    Stmt& bind(int i, int64_t v) {
        sqlite3_bind_int64(s_, i, v);
        return *this;
    }
    Stmt& bind_blob(int i, const void* p, size_t n) {
        sqlite3_bind_blob(s_, i, p, static_cast<int>(n), SQLITE_TRANSIENT);
        return *this;
    }
    bool step() {
        const int rc = sqlite3_step(s_);
        if (rc == SQLITE_ROW) return true;
        if (rc == SQLITE_DONE) return false;
        throw std::runtime_error(std::string("SQLite: ") + sqlite3_errmsg(db_));
    }
    void run() {
        while (step()) {
        }
    }
    void reset() {
        sqlite3_reset(s_);
        sqlite3_clear_bindings(s_);
    }
    std::string text(int col) const {
        const auto* p = sqlite3_column_text(s_, col);
        return p ? std::string(reinterpret_cast<const char*>(p), static_cast<size_t>(sqlite3_column_bytes(s_, col))) : std::string();
    }
    int64_t i64(int col) const { return sqlite3_column_int64(s_, col); }
    std::vector<float> floats(int col) const {
        const auto n = static_cast<size_t>(sqlite3_column_bytes(s_, col));
        std::vector<float> v(n / sizeof(float));
        if (!v.empty()) std::memcpy(v.data(), sqlite3_column_blob(s_, col), v.size() * sizeof(float));
        return v;
    }

private:
    sqlite3* db_;
    sqlite3_stmt* s_ = nullptr;
};

sqlite3* open(const std::string& path) {
    sqlite3* db = nullptr;
    if (sqlite3_open_v2(path.c_str(), &db, SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_FULLMUTEX, nullptr) != SQLITE_OK) {
        const std::string msg = db ? sqlite3_errmsg(db) : "out of memory";
        sqlite3_close(db);
        throw std::runtime_error("cannot open " + path + ": " + msg);
    }
    sqlite3_busy_timeout(db, 5000);
    return db;
}

class RepoFilter : public hnswlib::BaseFilterFunctor {
public:
    explicit RepoFilter(std::set<int64_t> ids) : ids_(std::move(ids)) {}
    bool operator()(hnswlib::labeltype label) override { return ids_.count(static_cast<int64_t>(label >> kRepoShift)) > 0; }

private:
    std::set<int64_t> ids_;
};

}  // namespace

std::string embedding_hash(const std::string& input) { return sha256_hex(input); }

Store::Store(const std::string& dir, const std::string& embedder_signature, int dims) : dir_(dir), dims_(dims) {
    if (dims_ <= 0) throw std::invalid_argument("embedding dimensions must be positive");
    fs::create_directories(dir_);
    open_db();

    std::string stored_sig;
    {
        Stmt q(db_, "SELECT value FROM meta WHERE key = 'embedder'");
        if (q.step()) stored_sig = q.text(0);
    }
    const std::string sig = embedder_signature + "/" + std::to_string(dims_);
    if (stored_sig != sig) {
        if (!stored_sig.empty()) {
            OPCA_LOG_WARN("store", "embedding model changed (%s -> %s): dropping the index, full re-index follows",
                          stored_sig.c_str(), sig.c_str());
        }
        exec("BEGIN");
        exec("DELETE FROM chunks; DELETE FROM files; DELETE FROM vectors; UPDATE repos SET commit_id = ''");
        Stmt(db_, "INSERT OR REPLACE INTO meta(key, value) VALUES ('embedder', ?)").bind(1, sig).run();
        exec("COMMIT");
        fs::remove(fs::path(dir_) / "vectors.hnsw");
    }

    space_ = std::make_unique<hnswlib::InnerProductSpace>(static_cast<size_t>(dims_));
    const auto graph_file = (fs::path(dir_) / "vectors.hnsw").string();
    std::string clean;
    {
        Stmt q(db_, "SELECT value FROM meta WHERE key = 'graph_clean'");
        if (q.step()) clean = q.text(0);
    }
    bool loaded = false;
    if (clean == "1" && fs::exists(graph_file)) {
        try {
            graph_ = std::make_unique<hnswlib::HierarchicalNSW<float>>(space_.get(), graph_file, false, 0, false);
            const auto live = graph_->getCurrentElementCount() - graph_->getDeletedCount();
            Stmt q(db_, "SELECT COUNT(*) FROM chunks");
            q.step();
            loaded = static_cast<int64_t>(live) == q.i64(0);
        } catch (const std::exception& e) {
            OPCA_LOG_WARN("store", "cannot load %s (%s): rebuilding", graph_file.c_str(), e.what());
        }
    }
    if (loaded) {
        graph_->setEf(kEfSearch);
    } else {
        rebuild();
    }
}

Store::~Store() {
    try {
        if (dirty_) save();
    } catch (const std::exception& e) {
        OPCA_LOG_ERROR("store", "saving the graph at shutdown failed: %s", e.what());
    }
    sqlite3_close(reader_);
    sqlite3_close(db_);
}

void Store::open_db() {
    const auto path = (fs::path(dir_) / "meta.sqlite").string();
    db_ = open(path);
    exec("PRAGMA journal_mode=WAL");
    exec("PRAGMA synchronous=NORMAL");
    exec("PRAGMA foreign_keys=ON");
    exec("CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT NOT NULL)");
    exec("CREATE TABLE IF NOT EXISTS repos(id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT UNIQUE NOT NULL, "
         "commit_id TEXT NOT NULL DEFAULT '', indexed_at INTEGER NOT NULL DEFAULT 0)");
    exec("CREATE TABLE IF NOT EXISTS files(repo TEXT NOT NULL, path TEXT NOT NULL, blob TEXT NOT NULL, PRIMARY KEY(repo, path))");
    exec("CREATE TABLE IF NOT EXISTS chunks(id INTEGER PRIMARY KEY AUTOINCREMENT, repo TEXT NOT NULL, path TEXT NOT NULL, "
         "start_line INTEGER NOT NULL, end_line INTEGER NOT NULL, symbol TEXT NOT NULL, kind TEXT NOT NULL, text TEXT NOT NULL, "
         "hash TEXT NOT NULL, tokens INTEGER NOT NULL)");
    exec("CREATE INDEX IF NOT EXISTS chunks_by_file ON chunks(repo, path)");
    exec("CREATE TABLE IF NOT EXISTS vectors(hash TEXT PRIMARY KEY, data BLOB NOT NULL)");
    reader_ = open(path);
    sqlite3_exec(reader_, "PRAGMA query_only=ON", nullptr, nullptr, nullptr);
}

void Store::exec(const char* sql) {
    char* err = nullptr;
    if (sqlite3_exec(db_, sql, nullptr, nullptr, &err) != SQLITE_OK) {
        const std::string msg = err ? err : "unknown error";
        sqlite3_free(err);
        throw std::runtime_error("SQLite: " + msg + " in: " + sql);
    }
}

int64_t Store::repo_id(const std::string& repo, bool create) {
    {
        Stmt q(db_, "SELECT id FROM repos WHERE name = ?");
        q.bind(1, repo);
        if (q.step()) return q.i64(0);
    }
    if (!create) return 0;
    Stmt ins(db_, "INSERT INTO repos(name) VALUES (?)");
    ins.bind(1, repo).run();
    return sqlite3_last_insert_rowid(db_);
}

std::string Store::repo_commit(const std::string& repo) {
    std::lock_guard lock(write_mutex_);
    Stmt q(db_, "SELECT commit_id FROM repos WHERE name = ?");
    q.bind(1, repo);
    return q.step() ? q.text(0) : std::string();
}

void Store::set_repo_commit(const std::string& repo, const std::string& commit) {
    std::lock_guard lock(write_mutex_);
    repo_id(repo, true);
    Stmt u(db_, "UPDATE repos SET commit_id = ?, indexed_at = strftime('%s','now') WHERE name = ?");
    u.bind(1, commit).bind(2, repo).run();
}

std::vector<std::string> Store::repos() {
    std::lock_guard lock(write_mutex_);
    std::vector<std::string> out;
    Stmt q(db_, "SELECT name FROM repos ORDER BY name");
    while (q.step()) out.push_back(q.text(0));
    return out;
}

void Store::remove_repo(const std::string& repo) {
    std::vector<std::string> paths;
    {
        std::lock_guard lock(write_mutex_);
        Stmt q(db_, "SELECT path FROM files WHERE repo = ?");
        q.bind(1, repo);
        while (q.step()) paths.push_back(q.text(0));
    }
    for (const auto& p : paths) remove_file(repo, p);
    std::lock_guard lock(write_mutex_);
    Stmt(db_, "DELETE FROM repos WHERE name = ?").bind(1, repo).run();
}

std::map<std::string, std::string> Store::file_blobs(const std::string& repo) {
    std::lock_guard lock(write_mutex_);
    std::map<std::string, std::string> out;
    Stmt q(db_, "SELECT path, blob FROM files WHERE repo = ?");
    q.bind(1, repo);
    while (q.step()) out.emplace(q.text(0), q.text(1));
    return out;
}

std::optional<std::vector<float>> Store::cached_vector(const std::string& hash) {
    std::lock_guard lock(write_mutex_);
    Stmt q(db_, "SELECT data FROM vectors WHERE hash = ?");
    q.bind(1, hash);
    if (!q.step()) return std::nullopt;
    auto v = q.floats(0);
    if (static_cast<int>(v.size()) != dims_) return std::nullopt;
    return v;
}

void Store::ensure_capacity(size_t extra) {
    const size_t need = graph_->getCurrentElementCount() + extra;
    if (need > graph_->getMaxElements()) graph_->resizeIndex(std::max(need, graph_->getMaxElements() * 2));
}

void Store::add_to_graph(int64_t label, const float* v) { graph_->addPoint(v, static_cast<hnswlib::labeltype>(label)); }

void Store::replace_file(const std::string& repo, const std::string& path, const std::string& blob,
                         const std::vector<NewChunk>& chunks) {
    for (const auto& c : chunks) {
        if (static_cast<int>(c.vector.size()) != dims_) throw std::invalid_argument("chunk vector has the wrong dimensions");
    }
    std::lock_guard lock(write_mutex_);
    const int64_t rid = repo_id(repo, true);
    std::vector<int64_t> old_ids;
    std::vector<std::pair<int64_t, const NewChunk*>> added;
    exec("BEGIN IMMEDIATE");
    try {
        {
            Stmt q(db_, "SELECT id FROM chunks WHERE repo = ? AND path = ?");
            q.bind(1, repo).bind(2, path);
            while (q.step()) old_ids.push_back(q.i64(0));
        }
        Stmt(db_, "DELETE FROM chunks WHERE repo = ? AND path = ?").bind(1, repo).bind(2, path).run();
        Stmt ins(db_, "INSERT INTO chunks(repo, path, start_line, end_line, symbol, kind, text, hash, tokens) VALUES (?,?,?,?,?,?,?,?,?)");
        Stmt vec(db_, "INSERT OR IGNORE INTO vectors(hash, data) VALUES (?, ?)");
        for (const auto& c : chunks) {
            ins.reset();
            ins.bind(1, repo).bind(2, path).bind(3, int64_t{c.start_line}).bind(4, int64_t{c.end_line}).bind(5, c.symbol)
                .bind(6, c.kind).bind(7, c.text).bind(8, c.hash).bind(9, int64_t{c.tokens}).run();
            added.emplace_back(sqlite3_last_insert_rowid(db_), &c);
            vec.reset();
            vec.bind(1, c.hash).bind_blob(2, c.vector.data(), c.vector.size() * sizeof(float)).run();
        }
        Stmt(db_, "INSERT OR REPLACE INTO files(repo, path, blob) VALUES (?, ?, ?)").bind(1, repo).bind(2, path).bind(3, blob).run();
        Stmt(db_, "INSERT OR REPLACE INTO meta(key, value) VALUES ('graph_clean', '0')").run();
        exec("COMMIT");
    } catch (...) {
        exec("ROLLBACK");
        throw;
    }
    std::unique_lock g(graph_mutex_);
    for (int64_t id : old_ids) {
        try {
            graph_->markDelete(static_cast<hnswlib::labeltype>((rid << kRepoShift) | id));
        } catch (const std::exception&) {
            // Not in the graph (e.g. rebuilt without it): nothing to delete.
        }
    }
    ensure_capacity(added.size());
    for (const auto& [id, c] : added) add_to_graph((rid << kRepoShift) | (id & kChunkMask), c->vector.data());
    dirty_ = true;
}

void Store::remove_file(const std::string& repo, const std::string& path) {
    std::lock_guard lock(write_mutex_);
    const int64_t rid = repo_id(repo, false);
    std::vector<int64_t> old_ids;
    {
        Stmt q(db_, "SELECT id FROM chunks WHERE repo = ? AND path = ?");
        q.bind(1, repo).bind(2, path);
        while (q.step()) old_ids.push_back(q.i64(0));
    }
    exec("BEGIN IMMEDIATE");
    try {
        Stmt(db_, "DELETE FROM chunks WHERE repo = ? AND path = ?").bind(1, repo).bind(2, path).run();
        Stmt(db_, "DELETE FROM files WHERE repo = ? AND path = ?").bind(1, repo).bind(2, path).run();
        Stmt(db_, "INSERT OR REPLACE INTO meta(key, value) VALUES ('graph_clean', '0')").run();
        exec("COMMIT");
    } catch (...) {
        exec("ROLLBACK");
        throw;
    }
    std::unique_lock g(graph_mutex_);
    for (int64_t id : old_ids) {
        try {
            graph_->markDelete(static_cast<hnswlib::labeltype>((rid << kRepoShift) | id));
        } catch (const std::exception&) {
        }
    }
    dirty_ = true;
}

std::vector<Hit> Store::search(const std::vector<float>& query, size_t k, const std::set<std::string>& repos) {
    std::vector<Hit> out;
    if (repos.empty() || k == 0 || static_cast<int>(query.size()) != dims_) return out;
    std::set<int64_t> ids;
    {
        std::lock_guard lock(read_mutex_);
        Stmt q(reader_, "SELECT id, name FROM repos");
        while (q.step()) {
            if (repos.count(q.text(1))) ids.insert(q.i64(0));
        }
    }
    if (ids.empty()) return out;
    RepoFilter filter(ids);
    std::vector<std::pair<float, int64_t>> found;
    {
        std::shared_lock g(graph_mutex_);
        if (graph_->getCurrentElementCount() == graph_->getDeletedCount()) return out;
        auto pq = graph_->searchKnn(query.data(), k, &filter);
        while (!pq.empty()) {
            found.emplace_back(1.0f - pq.top().first, static_cast<int64_t>(pq.top().second) & kChunkMask);
            pq.pop();
        }
    }
    std::sort(found.begin(), found.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    std::lock_guard lock(read_mutex_);
    Stmt q(reader_, "SELECT id, repo, path, start_line, end_line, symbol, kind, text, tokens FROM chunks WHERE id = ?");
    for (const auto& [score, id] : found) {
        q.reset();
        q.bind(1, id);
        if (!q.step()) continue;  // deleted between the graph walk and now
        Hit h;
        h.score = score;
        h.chunk.id = q.i64(0);
        h.chunk.repo = q.text(1);
        h.chunk.path = q.text(2);
        h.chunk.start_line = static_cast<int>(q.i64(3));
        h.chunk.end_line = static_cast<int>(q.i64(4));
        h.chunk.symbol = q.text(5);
        h.chunk.kind = q.text(6);
        h.chunk.text = q.text(7);
        h.chunk.tokens = static_cast<int>(q.i64(8));
        out.push_back(std::move(h));
    }
    return out;
}

void Store::save() {
    std::lock_guard lock(write_mutex_);
    const auto final_path = (fs::path(dir_) / "vectors.hnsw").string();
    const auto tmp = final_path + ".tmp";
    {
        std::shared_lock g(graph_mutex_);
        graph_->saveIndex(tmp);
    }
    fs::rename(tmp, final_path);
    Stmt(db_, "INSERT OR REPLACE INTO meta(key, value) VALUES ('graph_clean', '1')").run();
    dirty_ = false;
}

void Store::rebuild() {
    std::lock_guard lock(write_mutex_);
    size_t n = 0;
    {
        Stmt q(db_, "SELECT COUNT(*) FROM chunks");
        q.step();
        n = static_cast<size_t>(q.i64(0));
    }
    auto fresh = std::make_unique<hnswlib::HierarchicalNSW<float>>(space_.get(), std::max<size_t>(1024, n + n / 4), kM,
                                                                     kEfConstruction, 42, false);
    fresh->setEf(kEfSearch);
    Stmt q(db_, "SELECT c.id, r.id, v.data FROM chunks c JOIN repos r ON r.name = c.repo JOIN vectors v ON v.hash = c.hash");
    size_t added = 0;
    while (q.step()) {
        const auto v = q.floats(2);
        if (static_cast<int>(v.size()) != dims_) continue;
        fresh->addPoint(v.data(), static_cast<hnswlib::labeltype>((q.i64(1) << kRepoShift) | (q.i64(0) & kChunkMask)));
        ++added;
    }
    {
        std::unique_lock g(graph_mutex_);
        graph_ = std::move(fresh);
    }
    dirty_ = true;
    if (added > 0) OPCA_LOG_INFO("store", "vector graph rebuilt: %zu chunks", added);
}

bool Store::maybe_compact(double ratio) {
    size_t total = 0, deleted = 0;
    {
        std::shared_lock g(graph_mutex_);
        total = graph_->getCurrentElementCount();
        deleted = graph_->getDeletedCount();
    }
    if (total == 0 || static_cast<double>(deleted) / static_cast<double>(total) <= ratio) return false;
    rebuild();
    // Vectors no chunk uses any more.
    std::lock_guard lock(write_mutex_);
    exec("DELETE FROM vectors WHERE hash NOT IN (SELECT hash FROM chunks)");
    return true;
}

StoreStats Store::stats() {
    StoreStats s;
    s.dims = dims_;
    {
        std::lock_guard lock(read_mutex_);
        Stmt a(reader_, "SELECT (SELECT COUNT(*) FROM chunks), (SELECT COUNT(*) FROM files), (SELECT COUNT(*) FROM vectors)");
        a.step();
        s.chunks = static_cast<size_t>(a.i64(0));
        s.files = static_cast<size_t>(a.i64(1));
        s.vectors = static_cast<size_t>(a.i64(2));
    }
    std::shared_lock g(graph_mutex_);
    s.graph_elements = graph_->getCurrentElementCount();
    s.graph_deleted = graph_->getDeletedCount();
    return s;
}

}  // namespace opca::context
