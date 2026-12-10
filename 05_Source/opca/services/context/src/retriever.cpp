#include "opca/context/retriever.hpp"

#include "opca/common/fim_text.hpp"
#include "opca/common/log.hpp"

#include <algorithm>
#include <cctype>
#include <set>

namespace opca::context {

namespace {

using json = nlohmann::json;

int indent_of(std::string_view line) {
    int n = 0;
    for (char c : line) {
        if (c == ' ') ++n;
        else if (c == '\t') n += 4;
        else break;
    }
    return n;
}

std::string_view trim(std::string_view s) {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.remove_prefix(1);
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.remove_suffix(1);
    return s;
}

std::vector<std::string_view> split_lines(std::string_view s) {
    std::vector<std::string_view> out;
    size_t pos = 0;
    while (pos <= s.size()) {
        const size_t nl = s.find('\n', pos);
        if (nl == std::string_view::npos) {
            out.push_back(s.substr(pos));
            break;
        }
        out.push_back(s.substr(pos, nl - pos));
        pos = nl + 1;
    }
    return out;
}

bool is_comment_line(std::string_view t) {
    return t.rfind("//", 0) == 0 || t.rfind("/*", 0) == 0 || t.rfind("*", 0) == 0 || t.rfind("#", 0) == 0 ||
           t.rfind("--", 0) == 0;
}

bool looks_like_header(std::string_view t) {
    if (t.empty() || is_comment_line(t)) return false;
    const char last = t.back();
    if (last == '{' || last == ':' || last == ')' || last == '>') return true;
    for (const char* kw : {"def ", "class ", "function ", "fn ", "func ", "struct ", "namespace ", "impl ", "interface "}) {
        if (t.find(kw) != std::string_view::npos) return true;
    }
    return false;
}

// First non-empty line of a chunk, used to recognise code that is already in the prompt.
std::string signature_line(const std::string& text) {
    for (auto l : split_lines(text)) {
        const auto t = trim(l);
        if (t.size() >= 12 && !is_comment_line(t)) return std::string(t);
    }
    return {};
}

std::string chunk_name(const StoredChunk& c) { return c.repo + "/" + c.path; }

bool same_file(const StoredChunk& c, const std::string& filename) {
    if (filename.empty()) return false;
    const std::string full = chunk_name(c);
    // The IDE sends a workspace-relative or absolute path; compare the trailing components.
    const auto ends = [](const std::string& a, const std::string& b) {
        return a.size() >= b.size() && a.compare(a.size() - b.size(), b.size(), b) == 0 &&
               (a.size() == b.size() || a[a.size() - b.size() - 1] == '/');
    };
    return ends(filename, c.path) || ends(full, filename);
}

std::string language_hint(const std::string& path) {
    const Lang l = language_for(path);
    return l == Lang::Other ? std::string() : std::string(lang_name(l));
}

}  // namespace

std::string fim_anchor(std::string_view prefix) {
    auto lines = split_lines(prefix);
    if (lines.size() > 400) lines.erase(lines.begin(), lines.end() - 400);
    // Indentation of the cursor's line (or of the last non-blank line before it).
    int cur = -1;
    for (auto it = lines.rbegin(); it != lines.rend(); ++it) {
        if (!trim(*it).empty()) {
            cur = indent_of(*it);
            break;
        }
    }
    if (cur <= 0) return {};  // top level: nothing encloses the cursor
    for (size_t i = lines.size(); i-- > 0;) {
        const auto t = trim(lines[i]);
        if (t.empty() || is_comment_line(t)) continue;
        const int ind = indent_of(lines[i]);
        if (ind >= cur) continue;
        if (t == "{") {  // brace on its own line: the header is above it
            for (size_t j = i; j-- > 0;) {
                const auto h = trim(lines[j]);
                if (h.empty()) continue;
                return std::string(h.substr(0, 200));
            }
            return {};
        }
        if (looks_like_header(t)) return std::string(t.substr(0, 200));
        cur = ind;  // a statement at lower indentation: keep looking outward
    }
    return {};
}

std::string fim_query(std::string_view prefix, std::string_view suffix, int prefix_lines, int suffix_lines) {
    auto p = split_lines(prefix);
    if (static_cast<int>(p.size()) > prefix_lines) p.erase(p.begin(), p.end() - prefix_lines);
    auto s = split_lines(suffix);
    if (static_cast<int>(s.size()) > suffix_lines) s.resize(static_cast<size_t>(suffix_lines));
    std::string q;
    for (auto l : p) q.append(l).push_back('\n');
    for (auto l : s) q.append(l).push_back('\n');
    return q;
}

Retriever::Retriever(const Config& cfg, Store& store, Embedder& embedder, const Tokenizer& tokenizer, metrics::Registry& metrics)
    : cfg_(cfg), store_(store), embedder_(embedder), tok_(tokenizer), metrics_(metrics) {}

Retriever::~Retriever() { stop(); }

void Retriever::start() {
    std::lock_guard lock(mutex_);
    if (!workers_.empty()) return;
    stopping_ = false;
    for (int i = 0; i < cfg_.retrieval.workers; ++i) workers_.emplace_back([this] { worker(); });
}

void Retriever::stop() {
    {
        std::lock_guard lock(mutex_);
        stopping_ = true;
    }
    cv_.notify_all();
    for (auto& t : workers_) t.join();
    workers_.clear();
}

std::vector<Hit> Retriever::search(const std::string& query, const std::string& user, int top_k, const std::vector<std::string>& repos) {
    const auto allowed_list = cfg_.repos_for(user);
    std::set<std::string> allowed(allowed_list.begin(), allowed_list.end());
    if (!repos.empty()) {
        std::set<std::string> narrowed;
        for (const auto& r : repos) {
            if (allowed.count(r)) narrowed.insert(r);
        }
        allowed = std::move(narrowed);
    }
    if (allowed.empty() || query.empty()) return {};
    const auto t0 = std::chrono::steady_clock::now();
    const auto vec = embedder_.embed({query}, true);
    auto hits = store_.search(vec.at(0), static_cast<size_t>(cfg_.retrieval.candidates), allowed);
    hits.erase(std::remove_if(hits.begin(), hits.end(), [&](const Hit& h) { return h.score < cfg_.retrieval.min_score; }),
               hits.end());
    if (static_cast<int>(hits.size()) > top_k) hits.resize(static_cast<size_t>(top_k));
    metrics_.histogram("opca_context_search_seconds", "Query embedding plus vector search", metrics::Registry::latency_buckets_seconds())
        .observe(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    return hits;
}

std::vector<Hit> Retriever::fim_snippets(const std::string& user, const std::string& key, const std::string& query) {
    std::lock_guard lock(mutex_);
    auto it = cache_.find(user);
    if (it == cache_.end()) {
        if (static_cast<int>(cache_.size()) >= cfg_.retrieval.cache_users && !lru_.empty()) {
            cache_.erase(lru_.back());
            lru_.pop_back();
        }
        lru_.push_front(user);
        it = cache_.emplace(user, UserCache{}).first;
        it->second.lru = lru_.begin();
        it->second.key = "\x01";  // nothing computed yet
    } else {
        lru_.splice(lru_.begin(), lru_, it->second.lru);
    }
    UserCache& c = it->second;
    if (c.key == key) {
        metrics_.counter("opca_context_fim_cache_total", "Inline-completion snippet lookups", {{"result", "hit"}}).inc();
        return c.hits;
    }
    metrics_.counter("opca_context_fim_cache_total", "Inline-completion snippet lookups", {{"result", "stale"}}).inc();
    if (c.pending_key != key) {
        c.pending_key = key;
        c.pending_query = query;
        if (!c.queued && !workers_.empty()) {
            c.queued = true;
            queue_.push_back(user);
            cv_.notify_one();
        }
    }
    return c.hits;
}

void Retriever::worker() {
    while (true) {
        std::string user, key, query;
        {
            std::unique_lock lock(mutex_);
            cv_.wait(lock, [this] { return stopping_ || !queue_.empty(); });
            if (stopping_) return;
            user = queue_.front();
            queue_.pop_front();
            auto it = cache_.find(user);
            if (it == cache_.end()) continue;
            it->second.queued = false;
            key = it->second.pending_key;
            query = it->second.pending_query;
        }
        std::vector<Hit> hits;
        try {
            hits = search(query, user, cfg_.retrieval.top_k);
        } catch (const std::exception& e) {
            OPCA_LOG_WARN("retriever", "background search failed: %s", e.what());
            continue;  // keep the old set; the next keystroke in a new block retries
        }
        std::lock_guard lock(mutex_);
        auto it = cache_.find(user);
        if (it == cache_.end()) continue;
        it->second.key = key;
        it->second.hits = std::move(hits);
        if (it->second.pending_key == key) it->second.pending_key.clear();
    }
}

Retriever::Result Retriever::augment(const std::string& endpoint, json body, const std::string& user, bool want_chat_context) {
    if (!body.is_object()) return {std::move(body), false, 0, 0};
    const auto str = [&](const char* k) {
        const auto it = body.find(k);
        return it != body.end() && it->is_string() ? it->get<std::string>() : std::string();
    };
    if (endpoint == "infill") {
        const std::string prefix = str("input_prefix"), suffix = str("input_suffix"), filename = str("filename");
        return augment_fim(std::move(body), user, prefix, suffix, filename);
    }
    if (endpoint == "completions" || endpoint == "completion") {
        std::string prompt = str("prompt");
        if (prompt.empty() && body.contains("prompt") && body["prompt"].is_array() && body["prompt"].size() == 1 &&
            body["prompt"][0].is_string()) {
            prompt = body["prompt"][0].get<std::string>();
        }
        if (body.contains("suffix")) return augment_fim(std::move(body), user, prompt, str("suffix"), str("filename"));
        // A FIM prompt the client templated itself (Continue): opca-inferd recognises it too.
        if (auto ft = parse_fim_text(prompt)) {
            const std::string filename = str("filename").empty() ? ft->filename : str("filename");
            return augment_fim(std::move(body), user, ft->prefix, ft->suffix, filename);
        }
        return {std::move(body), false, 0, 0};  // a plain completion, not FIM
    }
    if (endpoint == "chat") {
        const auto oc = body.find("opca_context");
        const bool had_field = oc != body.end();
        const bool asked = want_chat_context || (had_field && ((oc->is_boolean() && oc->get<bool>()) || oc->is_object()));
        if (had_field) body.erase(oc);  // opca-inferd does not know it
        if (!asked) return {std::move(body), had_field, 0, 0};
        return augment_chat(std::move(body), user);
    }
    return {std::move(body), false, 0, 0};
}

Retriever::Result Retriever::augment_fim(json body, const std::string& user, const std::string& prefix, const std::string& suffix,
                                         const std::string& filename) {
    json extra = json::array();
    if (const auto it = body.find("input_extra"); it != body.end()) {
        if (!it->is_array()) return {std::move(body), false, 0, 0};  // let opca-inferd report the error
        extra = *it;
    }
    int existing_tokens = 0;
    std::set<std::string> existing_texts;
    for (const auto& c : extra) {
        if (!c.is_object()) continue;
        const std::string t = c.value("text", std::string());
        existing_tokens += tok_.count(c.value("filename", std::string())) + tok_.count(t) + 2;
        existing_texts.insert(t);
    }
    const int room = std::min(cfg_.budgets.fim_tokens, cfg_.budgets.fim_total_extra_tokens - existing_tokens);
    if (room <= 0) return {std::move(body), false, 0, 0};

    const std::string key = filename + "\x1f" + fim_anchor(prefix);
    const auto hits = fim_snippets(user, key, fim_query(prefix, suffix, cfg_.retrieval.query_prefix_lines, cfg_.retrieval.query_suffix_lines));

    std::vector<const Hit*> chosen;
    int used = 0;
    constexpr size_t kMaxExtraChunks = 64;  // opca-inferd refuses more (llama.vscode alone sends up to ring_n_chunks)
    for (const auto& h : hits) {
        if (chosen.size() + extra.size() >= kMaxExtraChunks) break;
        if (same_file(h.chunk, filename)) continue;  // the IDE has the live version of this file
        if (existing_texts.count(h.chunk.text)) continue;
        const std::string sig = signature_line(h.chunk.text);
        if (!sig.empty() && (prefix.find(sig) != std::string::npos || suffix.find(sig) != std::string::npos)) continue;
        const int cost = h.chunk.tokens + tok_.count(chunk_name(h.chunk)) + 2;
        if (used + cost > room) continue;
        used += cost;
        chosen.push_back(&h);
    }
    if (chosen.empty()) return {std::move(body), false, 0, 0};
    std::sort(chosen.begin(), chosen.end(), [](const Hit* a, const Hit* b) {
        return std::tie(a->chunk.repo, a->chunk.path, a->chunk.start_line) < std::tie(b->chunk.repo, b->chunk.path, b->chunk.start_line);
    });
    json merged = json::array();
    for (const Hit* h : chosen) merged.push_back({{"filename", chunk_name(h->chunk)}, {"text", h->chunk.text}});
    for (auto& c : extra) merged.push_back(std::move(c));
    body["input_extra"] = std::move(merged);
    metrics_.counter("opca_context_augmented_total", "Requests given repository context", {{"endpoint", "fim"}}).inc();
    return {std::move(body), true, static_cast<int>(chosen.size()), used};
}

Retriever::Result Retriever::augment_chat(json body, const std::string& user) {
    auto& messages = body["messages"];
    if (!messages.is_array() || messages.empty()) return {std::move(body), true, 0, 0};
    std::string query;
    for (auto it = messages.rbegin(); it != messages.rend(); ++it) {
        if (!it->is_object() || it->value("role", std::string()) != "user") continue;
        const auto& content = (*it)["content"];
        if (content.is_string()) {
            query = content.get<std::string>();
        } else if (content.is_array()) {
            for (const auto& part : content) {
                if (part.is_object() && part.value("type", std::string()) == "text") query += part.value("text", std::string()) + "\n";
            }
        }
        break;
    }
    if (query.empty()) return {std::move(body), true, 0, 0};
    const auto hits = search(query, user, cfg_.retrieval.top_k);
    std::string block = "Code from the team's repositories that may be relevant (retrieved automatically; it may be partial or "
                        "unrelated):\n";
    int used = tok_.count(block);
    int n = 0;
    for (const auto& h : hits) {
        std::string part = "\n### " + chunk_name(h.chunk) + " (lines " + std::to_string(h.chunk.start_line) + "-" +
                           std::to_string(h.chunk.end_line) + ")\n```" + language_hint(h.chunk.path) + "\n" + h.chunk.text + "\n```\n";
        const int cost = tok_.count(part);
        if (used + cost > cfg_.budgets.chat_tokens) continue;
        block += part;
        used += cost;
        ++n;
    }
    if (n == 0) return {std::move(body), true, 0, 0};
    auto& first = messages[0];
    if (first.is_object() && first.value("role", std::string()) == "system" && first["content"].is_string()) {
        first["content"] = first["content"].get<std::string>() + "\n\n" + block;
    } else {
        messages.insert(messages.begin(), json{{"role", "system"}, {"content", block}});
    }
    metrics_.counter("opca_context_augmented_total", "Requests given repository context", {{"endpoint", "chat"}}).inc();
    return {std::move(body), true, n, used};
}

}  // namespace opca::context
