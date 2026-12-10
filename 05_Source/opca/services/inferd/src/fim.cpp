#include "opca/inferd/fim.hpp"

#include <algorithm>
#include <stdexcept>

namespace opca::inferd {
namespace {

void append(std::vector<Token>& dst, const std::vector<Token>& src) { dst.insert(dst.end(), src.begin(), src.end()); }

// Chunk separator used when the model has no [SEP] token (same bytes llama-server uses).
constexpr std::string_view kChunkSeparator = "\n\n--- snippet ---\n\n";

// Prefix tokens to drop from the front so that `over` tokens go: rounded up to a step of up to
// kPrefixDropStep (an eighth of the limit for small limits), so the start of the prompt stays put
// while the developer types and consecutive keystrokes share the cached prefix.
size_t prefix_drop(size_t over, size_t limit, size_t available) {
    const size_t step = std::max<size_t>(1, std::min<size_t>(kPrefixDropStep, limit / 8));
    return std::min(available, (over + step - 1) / step * step);
}

}  // namespace

FimPrompt build_fim_prompt(const FimInput& in, const FimSpecial& sp, const FimBudget& budget, const TokenizeFn& tokenize) {
    if (!sp.supported()) {
        throw std::invalid_argument("model has no fill-in-the-middle tokens");
    }
    FimPrompt out;

    // Extra context: whole chunks, dropping the least relevant (front) ones first.
    std::vector<std::vector<Token>> chunk_tokens;
    chunk_tokens.reserve(in.extra.size());
    for (const auto& c : in.extra) {
        std::vector<Token> t;
        if (sp.sep != kNoToken) {
            t.push_back(sp.sep);
            append(t, tokenize((c.filename.empty() ? std::string("snippet") : c.filename) + "\n"));
        } else {
            append(t, tokenize(kChunkSeparator));
        }
        append(t, tokenize(c.text));
        chunk_tokens.push_back(std::move(t));
    }
    std::vector<Token> repo_header;
    if (sp.rep != kNoToken && !in.extra.empty()) {
        repo_header.push_back(sp.rep);
        append(repo_header, tokenize((in.repo.empty() ? std::string("repo") : in.repo) + "\n"));
    }
    std::vector<Token> file_header;
    if (sp.sep != kNoToken) {
        file_header.push_back(sp.sep);
        append(file_header, tokenize((in.filename.empty() ? std::string("file") : in.filename) + "\n"));
    }

    std::vector<Token> prefix = tokenize(in.prefix);
    if (!in.prompt.empty()) append(prefix, tokenize(in.prompt));
    std::vector<Token> suffix = tokenize(in.suffix);

    // Section limits.
    if (prefix.size() > static_cast<size_t>(budget.max_prefix)) {
        const auto limit = static_cast<size_t>(budget.max_prefix);
        const size_t drop = prefix_drop(prefix.size() - limit, limit, prefix.size());
        prefix.erase(prefix.begin(), prefix.begin() + static_cast<std::ptrdiff_t>(drop));
        out.truncated = true;
    }
    if (suffix.size() > static_cast<size_t>(budget.max_suffix)) {
        suffix.resize(static_cast<size_t>(budget.max_suffix));
        out.truncated = true;
    }

    const size_t markers = 3 + (sp.add_bos && sp.bos != kNoToken ? 1 : 0);
    const size_t core = markers + file_header.size() + prefix.size() + suffix.size();
    const size_t total_cap = static_cast<size_t>(std::max(0, budget.max_total));
    // The core (file header + prefix + suffix) must fit; trim prefix, then suffix, if it does not.
    if (core > total_cap) {
        size_t over = core - total_cap;
        const size_t cut_prefix = prefix_drop(over, total_cap, prefix.size());
        prefix.erase(prefix.begin(), prefix.begin() + static_cast<std::ptrdiff_t>(cut_prefix));
        over -= std::min(over, cut_prefix);
        const size_t cut_suffix = std::min(over, suffix.size());
        suffix.resize(suffix.size() - cut_suffix);
        out.truncated = true;
    }
    const size_t core_now = markers + file_header.size() + prefix.size() + suffix.size();
    size_t extra_room = std::min(static_cast<size_t>(std::max(0, budget.max_extra)),
                                 total_cap > core_now ? total_cap - core_now : 0);

    std::vector<Token> extra;
    if (!chunk_tokens.empty() && extra_room > repo_header.size()) {
        size_t room = extra_room - repo_header.size();
        // Keep the last chunks that fit; a single oversized chunk keeps its tail.
        size_t first = chunk_tokens.size();
        size_t used = 0;
        while (first > 0 && used + chunk_tokens[first - 1].size() <= room) {
            used += chunk_tokens[first - 1].size();
            --first;
        }
        if (first > 0) out.truncated = true;
        if (first == chunk_tokens.size() && room > 0) {
            const auto& last = chunk_tokens.back();
            const size_t take = std::min(room, last.size());
            extra = repo_header;
            extra.insert(extra.end(), last.end() - static_cast<std::ptrdiff_t>(take), last.end());
            out.truncated = true;
        } else if (first < chunk_tokens.size()) {
            extra = repo_header;
            for (size_t i = first; i < chunk_tokens.size(); ++i) append(extra, chunk_tokens[i]);
        }
    } else if (!chunk_tokens.empty()) {
        out.truncated = true;
    }

    auto& t = out.tokens;
    t.reserve(extra.size() + core_now);
    append(t, extra);
    out.extra_len = extra.size();
    append(t, file_header);
    out.header_len = file_header.size();
    if (sp.add_bos && sp.bos != kNoToken) t.push_back(sp.bos);
    t.push_back(sp.pre);
    out.prefix_begin = t.size();
    append(t, prefix);
    out.prefix_len = prefix.size();
    t.push_back(sp.suf);
    out.suffix_begin = t.size();
    append(t, suffix);
    out.suffix_len = suffix.size();
    t.push_back(sp.mid);
    return out;
}

std::vector<Token> shrink_fim_prompt(const FimPrompt& p, size_t n_cached, size_t max_eval) {
    const auto& t = p.tokens;
    n_cached = std::min(n_cached, t.size());
    if (t.size() - n_cached <= max_eval) return t;

    const size_t E = p.extra_len;
    const size_t keep_extra = std::min(n_cached, E);
    // Tokens between the extra context and the prefix: file header, optional BOS, [PRE].
    const size_t head_len = p.prefix_begin - E;
    // Size of the shrunk prompt before any prefix (d) or suffix (s) cut.
    const size_t base = keep_extra + head_len + p.prefix_len + 1 + p.suffix_len + 1;

    size_t d = 0;
    size_t s = 0;
    // Cutting the uncached extra context alone leaves `base - keep_extra` tokens to evaluate when
    // the cache ends inside the extra context. Otherwise (cache reaches into the core) the early
    // return above did not fire, so the prefix must be cut.
    const bool cache_in_extra = n_cached < E;
    if (!cache_in_extra || base - keep_extra > max_eval) {
        // Once prefix tokens are cut, the cache survives only up to the start of the prefix.
        const size_t cached = cache_in_extra ? keep_extra : std::min(n_cached, p.prefix_begin);
        const size_t need = base - cached > max_eval ? base - cached - max_eval : 1;
        d = std::min(p.prefix_len, (need + kPrefixDropStep - 1) / kPrefixDropStep * kPrefixDropStep);
        const size_t left = base - d - cached;
        if (left > max_eval) s = std::min(p.suffix_len, left - max_eval);
    }

    std::vector<Token> out;
    out.reserve(base - d - s);
    out.insert(out.end(), t.begin(), t.begin() + static_cast<std::ptrdiff_t>(keep_extra));
    out.insert(out.end(), t.begin() + static_cast<std::ptrdiff_t>(E), t.begin() + static_cast<std::ptrdiff_t>(p.prefix_begin));
    out.insert(out.end(), t.begin() + static_cast<std::ptrdiff_t>(p.prefix_begin + d),
               t.begin() + static_cast<std::ptrdiff_t>(p.prefix_begin + p.prefix_len));
    out.push_back(t[p.suffix_begin - 1]);  // [SUF]
    out.insert(out.end(), t.begin() + static_cast<std::ptrdiff_t>(p.suffix_begin),
               t.begin() + static_cast<std::ptrdiff_t>(p.suffix_begin + p.suffix_len - s));
    out.push_back(t.back());  // [MID]
    return out;
}

}  // namespace opca::inferd
