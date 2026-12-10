#pragma once
// Fill-in-the-middle prompt construction, independent of llama.cpp so it can be unit-tested.
//
// Layout (repo-level FIM, as used by Qwen2.5-Coder and llama-server's /infill):
//   [REP]repo\n [SEP]file_a\n <chunk a> [SEP]file_b\n <chunk b> ...     <- extra context (stable, first)
//   [SEP]current_file\n                                                  <- current file header
//   [PRE]<prefix><prompt> [SUF]<suffix> [MID]                            <- the part that changes per keystroke
// Stable parts come first so consecutive keystrokes share a long KV-cache prefix.

#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace opca::inferd {

using Token = int32_t;
constexpr Token kNoToken = -1;

struct FimChunk {
    std::string filename;
    std::string text;
};

struct FimInput {
    std::string prefix;  // code before the cursor
    std::string suffix;  // code after the cursor
    std::string prompt;  // optional text appended to the prefix (llama-server "prompt" field)
    std::vector<FimChunk> extra;  // other files / retrieved snippets, most relevant last
    std::string filename;         // current file; empty if unknown
    std::string repo;             // repository name for the [REP] header
};

struct FimSpecial {
    Token pre = kNoToken, suf = kNoToken, mid = kNoToken;
    Token rep = kNoToken, sep = kNoToken;
    Token bos = kNoToken;
    bool add_bos = false;
    bool supported() const { return pre != kNoToken && suf != kNoToken && mid != kNoToken; }
};

struct FimBudget {
    int max_prefix = 1024;
    int max_suffix = 256;
    int max_extra = 2048;
    int max_total = 4096;  // whole prompt, i.e. slot context minus n_predict
};

// The built prompt plus the position of each section, so the engine can shrink it later
// (for a cold slot) without re-tokenizing.
struct FimPrompt {
    std::vector<Token> tokens;
    size_t extra_len = 0;      // [0, extra_len) = repo header + extra chunks
    size_t header_len = 0;     // [extra_len, extra_len + header_len) = current-file header
    size_t prefix_begin = 0;   // first prefix token (after [PRE]; BOS precedes [PRE] when the model adds one)
    size_t prefix_len = 0;
    size_t suffix_begin = 0;   // first suffix token (after [SUF])
    size_t suffix_len = 0;
    bool truncated = false;    // anything was cut to fit the budget
};

using TokenizeFn = std::function<std::vector<Token>(std::string_view)>;

// Throws std::invalid_argument if the model has no FIM tokens.
FimPrompt build_fim_prompt(const FimInput& in, const FimSpecial& sp, const FimBudget& budget, const TokenizeFn& tokenize);

// Cold-slot shrinking. The first n_cached tokens of p.tokens are already in the slot's KV cache
// (free); returns a prompt whose uncached part is at most max_eval tokens, or p.tokens unchanged
// if it already is. Order of cuts:
//   1. extra context that is not cached is dropped (the cached part of it is kept, it costs nothing);
//   2. prefix tokens from the front, in steps of kPrefixDropStep so the shrunk prompt stays the
//      same while the developer types and the next keystroke still reuses the cache;
//   3. suffix tokens from the end.
// Structure markers and the file header are always kept.
constexpr size_t kPrefixDropStep = 128;
std::vector<Token> shrink_fim_prompt(const FimPrompt& p, size_t n_cached, size_t max_eval);

}  // namespace opca::inferd
