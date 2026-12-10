#pragma once
// Retrieval and prompt assembly.
//
// Inline completion never waits for retrieval: each developer has a cached snippet set tied to
// the code block the cursor is in (its innermost enclosing header line, see fim_anchor()). A request
// gets the cached set at once; when the cursor has moved to another block, the set for the new block
// is computed in the background and used from the next keystroke. Keeping the set fixed while the
// developer types inside a block also keeps the front of the prompt fixed, so opca-inferd keeps
// reusing its KV cache.
//
// Snippets are packed by score into a token budget, then ordered by (repo, path, line) — stable —
// and placed before the IDE's own context chunks (opca-inferd treats the last chunks as the most
// relevant and drops from the front when over its limit). Chat gets snippets on request
// ("opca_context": true or X-OPCA-Context: repo), synchronously, in a system message.

#include "opca/common/metrics.hpp"
#include "opca/context/chunker.hpp"
#include "opca/context/config.hpp"
#include "opca/context/embedder.hpp"
#include "opca/context/store.hpp"

#include <nlohmann/json.hpp>

#include <condition_variable>
#include <deque>
#include <list>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace opca::context {

class Retriever {
public:
    Retriever(const Config& cfg, Store& store, Embedder& embedder, const Tokenizer& tokenizer, metrics::Registry& metrics);
    ~Retriever();

    void start();  // background refresh workers
    void stop();

    // Synchronous search within the user's repositories (optionally narrowed to `repos`).
    std::vector<Hit> search(const std::string& query, const std::string& user, int top_k, const std::vector<std::string>& repos = {});

    // The cached FIM snippet set for this user; schedules a refresh when `key` changed. Never blocks
    // on the embedding service.
    std::vector<Hit> fim_snippets(const std::string& user, const std::string& key, const std::string& query);

    struct Result {
        nlohmann::json body;
        bool changed = false;
        int chunks = 0;
        int tokens = 0;
    };
    // endpoint: "infill", "completions", "completion" (llama-server) or "chat".
    // `want_chat_context`: X-OPCA-Context: repo.
    Result augment(const std::string& endpoint, nlohmann::json body, const std::string& user, bool want_chat_context);

    const Tokenizer& tokenizer() const { return tok_; }

private:
    struct UserCache {
        std::string key;
        std::vector<Hit> hits;
        std::string pending_key;
        std::string pending_query;
        bool queued = false;
        std::list<std::string>::iterator lru;
    };
    void worker();
    Result augment_fim(nlohmann::json body, const std::string& user, const std::string& prefix, const std::string& suffix,
                       const std::string& filename);
    Result augment_chat(nlohmann::json body, const std::string& user);

    const Config& cfg_;
    Store& store_;
    Embedder& embedder_;
    const Tokenizer& tok_;
    metrics::Registry& metrics_;

    std::mutex mutex_;
    std::condition_variable cv_;
    std::map<std::string, UserCache> cache_;
    std::list<std::string> lru_;  // front = most recent
    std::deque<std::string> queue_;
    bool stopping_ = false;
    std::vector<std::thread> workers_;
};

// The innermost block header enclosing the end of `prefix` ("" at top level). Typing inside a block
// does not change it; moving into another function or class does.
std::string fim_anchor(std::string_view prefix);

// The FIM retrieval query: the last `prefix_lines` lines before the cursor and the first
// `suffix_lines` after it.
std::string fim_query(std::string_view prefix, std::string_view suffix, int prefix_lines, int suffix_lines);

}  // namespace opca::context
