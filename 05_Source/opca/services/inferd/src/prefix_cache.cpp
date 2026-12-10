#include "opca/inferd/prefix_cache.hpp"

#include <algorithm>

namespace opca::inferd {

size_t common_prefix(const std::vector<Token>& a, const std::vector<Token>& b) {
    const size_t n = std::min(a.size(), b.size());
    size_t i = 0;
    while (i < n && a[i] == b[i]) ++i;
    return i;
}

SlotChoice choose_slot(const std::vector<SlotView>& slots, const std::string& scope, const std::vector<Token>& prompt) {
    SlotChoice best;
    size_t best_lcp = 0;
    bool best_empty = false;
    int64_t best_used = 0;
    for (size_t i = 0; i < slots.size(); ++i) {
        const auto& s = slots[i];
        if (s.busy) continue;
        const size_t lcp = s.scope == scope ? common_prefix(s.cache, prompt) : 0;
        const bool empty = s.cache.empty();
        bool better = false;
        if (best.slot < 0) {
            better = true;
        } else if (lcp != best_lcp) {
            better = lcp > best_lcp;
        } else if (empty != best_empty) {
            better = empty;  // never evict someone's cache when a free slot exists
        } else {
            better = s.last_used < best_used;
        }
        if (better) {
            best.slot = static_cast<int>(i);
            best_lcp = lcp;
            best_empty = empty;
            best_used = s.last_used;
        }
    }
    if (best.slot >= 0 && !prompt.empty()) {
        best.n_keep = std::min(best_lcp, prompt.size() - 1);
    }
    return best;
}

ReusePlan plan_cache_reuse(const std::vector<Token>& cache, const std::vector<Token>& prompt, size_t n_prefix,
                           size_t min_chunk) {
    ReusePlan plan;
    plan.n_past = n_prefix;
    if (min_chunk == 0) return plan;
    size_t head_c = n_prefix;
    size_t head_p = n_prefix;
    // Never cover the last prompt token: it must be evaluated to produce logits.
    const size_t prompt_limit = prompt.empty() ? 0 : prompt.size() - 1;
    while (head_c < cache.size() && head_p < prompt_limit) {
        size_t n = 0;
        while (head_c + n < cache.size() && head_p + n < prompt_limit && cache[head_c + n] == prompt[head_p + n]) ++n;
        if (n >= min_chunk) {
            plan.moves.push_back({head_c, head_p, n});
            head_c += n;
            head_p += n;
            plan.n_past = head_p;
        } else {
            head_c += 1;
        }
    }
    return plan;
}

}  // namespace opca::inferd
