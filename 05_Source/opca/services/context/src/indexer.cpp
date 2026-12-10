#include "opca/context/indexer.hpp"

#include "opca/common/log.hpp"
#include "opca/secrets/secrets.hpp"

#include <chrono>
#include <ctime>
#include <set>

namespace opca::context {

namespace {

constexpr size_t kReadBatch = 64;

std::string embedding_input(const std::string& path, const std::string& text) { return path + "\n" + text; }

}  // namespace

Indexer::Indexer(const Config& cfg, Store& store, const Chunker& chunker, Embedder& embedder, metrics::Registry& metrics)
    : cfg_(cfg), store_(store), chunker_(chunker), embedder_(embedder), metrics_(metrics) {
    for (const auto& r : cfg_.repos) {
        RepoStatus s;
        s.name = r.name;
        s.kind = r.kind;
        s.revision = store_.repo_commit(r.name);
        if (!s.revision.empty()) s.state = "ready";
        status_.push_back(std::move(s));
    }
    // Repositories removed from the configuration leave the index.
    std::set<std::string> configured;
    for (const auto& r : cfg_.repos) configured.insert(r.name);
    for (const auto& name : store_.repos()) {
        if (!configured.count(name)) {
            OPCA_LOG_INFO("indexer", "repo %s is no longer configured: removing it from the index", name.c_str());
            store_.remove_repo(name);
        }
    }
}

Indexer::~Indexer() { stop(); }

std::unique_ptr<Source> Indexer::source_for(const RepoConfig& r) const {
    if (r.kind == "dir") return std::make_unique<DirSource>(r.path, cfg_.index.exclude_dirs);
    return std::make_unique<GitSource>(r.path, r.ref);
}

void Indexer::run_once() {
    std::lock_guard lock(run_mutex_);
    for (size_t i = 0; i < cfg_.repos.size(); ++i) index_repo(i);
    try {
        store_.maybe_compact(cfg_.index.compact_deleted_ratio);
        store_.save();
    } catch (const std::exception& e) {
        OPCA_LOG_ERROR("indexer", "saving the index failed: %s", e.what());
    }
    const auto st = store_.stats();
    metrics_.gauge("opca_context_chunks", "Chunks in the index").set(static_cast<double>(st.chunks));
    metrics_.gauge("opca_context_files", "Files in the index").set(static_cast<double>(st.files));
}

void Indexer::index_repo(size_t i) {
    const RepoConfig& repo = cfg_.repos[i];
    const auto t0 = std::chrono::steady_clock::now();
    auto set_status = [&](auto fn) {
        std::lock_guard lock(status_mutex_);
        fn(status_[i]);
    };
    const metrics::Labels l = {{"repo", repo.name}};
    try {
        auto src = source_for(repo);
        const std::string rev = src->revision();
        if (rev.empty()) throw std::runtime_error("cannot resolve " + repo.ref + " in " + repo.path);
        if (rev == store_.repo_commit(repo.name)) {
            set_status([&](RepoStatus& s) {
                s.state = "ready";
                s.error.clear();
            });
            return;
        }
        set_status([](RepoStatus& s) { s.state = "indexing"; });

        // What changed since the last pass, by blob id.
        auto stored = store_.file_blobs(repo.name);
        std::vector<SourceFile> changed;
        std::set<std::string> present;
        for (auto& f : src->list(rev)) {
            if (!wanted_path(f.path, cfg_.index) || f.size > cfg_.index.max_file_bytes) continue;
            present.insert(f.path);
            const auto it = stored.find(f.path);
            if (it == stored.end() || it->second != f.id) changed.push_back(std::move(f));
        }
        std::vector<std::string> removed;
        for (const auto& [path, blob] : stored) {
            if (!present.count(path)) removed.push_back(path);
        }

        size_t embedded = 0, cached = 0, redacted = 0;
        for (size_t b = 0; b < changed.size(); b += kReadBatch) {
            const std::vector<SourceFile> batch(changed.begin() + static_cast<std::ptrdiff_t>(b),
                                                changed.begin() + static_cast<std::ptrdiff_t>(std::min(changed.size(), b + kReadBatch)));
            const auto contents = src->read(batch);
            struct Pending {
                std::vector<NewChunk> chunks;
            };
            std::vector<Pending> files(batch.size());
            std::vector<std::string> to_embed;
            std::vector<std::pair<size_t, size_t>> to_embed_at;  // (file, chunk)
            for (size_t f = 0; f < batch.size(); ++f) {
                const std::string& content = contents[f];
                if (looks_binary(content) || looks_generated(batch[f].path, content)) continue;  // recorded with no chunks
                size_t n = 0;
                const std::string clean = secrets::redact_all(content, &n, /*keep_lines=*/true);
                redacted += n;
                for (auto& c : chunker_.chunk(batch[f].path, clean)) {
                    NewChunk nc;
                    nc.start_line = c.start_line;
                    nc.end_line = c.end_line;
                    nc.symbol = std::move(c.symbol);
                    nc.kind = std::move(c.kind);
                    nc.tokens = c.tokens;
                    const std::string input = embedding_input(batch[f].path, c.text);
                    nc.hash = embedding_hash(input);
                    nc.text = std::move(c.text);
                    if (auto v = store_.cached_vector(nc.hash)) {
                        nc.vector = std::move(*v);
                        ++cached;
                    } else {
                        to_embed.push_back(input);
                        to_embed_at.emplace_back(f, files[f].chunks.size());
                    }
                    files[f].chunks.push_back(std::move(nc));
                }
            }
            if (!to_embed.empty()) {
                auto vecs = embedder_.embed(to_embed, false);
                if (vecs.size() != to_embed.size()) throw std::runtime_error("the embedder returned the wrong number of vectors");
                for (size_t k = 0; k < vecs.size(); ++k) {
                    files[to_embed_at[k].first].chunks[to_embed_at[k].second].vector = std::move(vecs[k]);
                }
                embedded += vecs.size();
            }
            for (size_t f = 0; f < batch.size(); ++f) store_.replace_file(repo.name, batch[f].path, batch[f].id, files[f].chunks);
        }
        for (const auto& p : removed) store_.remove_file(repo.name, p);
        store_.set_repo_commit(repo.name, rev);

        const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        metrics_.counter("opca_context_index_runs_total", "Indexing passes that found changes", {{"repo", repo.name}, {"outcome", "ok"}}).inc();
        metrics_.counter("opca_context_files_indexed_total", "Files (re)indexed", l).inc(static_cast<double>(changed.size()));
        metrics_.counter("opca_context_chunks_embedded_total", "Chunk vectors computed", l).inc(static_cast<double>(embedded));
        metrics_.counter("opca_context_chunks_cached_total", "Chunk vectors reused from the cache", l).inc(static_cast<double>(cached));
        metrics_.counter("opca_context_secrets_redacted_total", "Secrets redacted before indexing", l).inc(static_cast<double>(redacted));
        metrics_.histogram("opca_context_index_seconds", "Duration of indexing passes that found changes",
                           {0.1, 0.5, 1, 5, 15, 60, 300, 1800, 7200}, l)
            .observe(secs);
        OPCA_LOG_INFO("indexer", "%s @ %.12s: %zu file(s) changed, %zu removed, %zu chunk(s) embedded, %zu cached, %zu secret(s) redacted, %.1f s",
                      repo.name.c_str(), rev.c_str(), changed.size(), removed.size(), embedded, cached, redacted, secs);
        set_status([&](RepoStatus& s) {
            s.state = "ready";
            s.error.clear();
            s.revision = rev;
            s.last_run_unix = static_cast<int64_t>(std::time(nullptr));
            s.last_seconds = secs;
            s.files_changed = changed.size();
            s.files_removed = removed.size();
            s.chunks_embedded = embedded;
            s.chunks_cached = cached;
            s.secrets_redacted = redacted;
        });
    } catch (const std::exception& e) {
        metrics_.counter("opca_context_index_runs_total", "Indexing passes that found changes", {{"repo", repo.name}, {"outcome", "error"}}).inc();
        OPCA_LOG_WARN("indexer", "%s: %s (will retry)", repo.name.c_str(), e.what());
        set_status([&](RepoStatus& s) {
            s.state = "error";
            s.error = e.what();
            s.last_run_unix = static_cast<int64_t>(std::time(nullptr));
        });
    }
}

void Indexer::start() {
    if (thread_.joinable()) return;
    stopping_ = false;
    thread_ = std::thread([this] {
        while (true) {
            run_once();
            std::unique_lock lock(wake_mutex_);
            wake_.wait_for(lock, std::chrono::seconds(cfg_.index.refresh_interval_s), [this] { return stopping_ || triggered_; });
            if (stopping_) return;
            triggered_ = false;
        }
    });
}

void Indexer::stop() {
    {
        std::lock_guard lock(wake_mutex_);
        stopping_ = true;
    }
    wake_.notify_all();
    if (thread_.joinable()) thread_.join();
}

void Indexer::trigger() {
    {
        std::lock_guard lock(wake_mutex_);
        triggered_ = true;
    }
    wake_.notify_all();
}

std::vector<RepoStatus> Indexer::status() const {
    std::lock_guard lock(status_mutex_);
    return status_;
}

}  // namespace opca::context
