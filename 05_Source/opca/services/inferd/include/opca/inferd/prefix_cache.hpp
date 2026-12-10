#pragma once
// Slot selection and KV-cache reuse planning. Pure functions over token vectors, so the policy is
// unit-tested without a model; the engine applies the resulting plan to llama.cpp's memory.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace opca::inferd {

using Token = int32_t;

size_t common_prefix(const std::vector<Token>& a, const std::vector<Token>& b);

struct SlotView {
    bool busy = false;
    std::string scope;            // cache scope of the tokens currently held (owner)
    std::vector<Token> cache;     // tokens whose KV entries are in the slot
    int64_t last_used = 0;        // monotonic timestamp, larger = more recent
};

struct SlotChoice {
    int slot = -1;      // -1: no idle slot
    size_t n_keep = 0;  // prompt tokens whose KV can be kept
};

// Picks an idle slot for a prompt. Only a slot whose cache belongs to the same scope can share a
// prefix (no reuse across users, threat model E6). Preference: longest shared prefix, then an
// empty slot, then the least recently used one. n_keep is capped at prompt.size() - 1 so the
// last prompt token is always evaluated and produces logits.
SlotChoice choose_slot(const std::vector<SlotView>& slots, const std::string& scope, const std::vector<Token>& prompt);

// KV shifting reuse (the algorithm llama-server uses for --cache-reuse): after the common prefix,
// runs of at least min_chunk tokens that appear in both the cache and the prompt, in order, are
// moved to their new positions instead of being recomputed.
struct KvMove {
    size_t from = 0;  // first cache position of the run
    size_t to = 0;    // its position in the new prompt (to <= from)
    size_t n = 0;
};
struct ReusePlan {
    size_t n_past = 0;           // prompt tokens covered after applying the moves
    std::vector<KvMove> moves;
};
ReusePlan plan_cache_reuse(const std::vector<Token>& cache, const std::vector<Token>& prompt, size_t n_prefix,
                           size_t min_chunk);

}  // namespace opca::inferd
