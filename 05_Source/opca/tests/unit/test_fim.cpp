#include "opca/inferd/fim.hpp"
#include "opca/inferd/prefix_cache.hpp"

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>

namespace {

using namespace opca::inferd;

// One token per byte, so token counts equal byte counts.
std::vector<Token> bytes(std::string_view s) {
    std::vector<Token> out;
    for (unsigned char c : s) out.push_back(c);
    return out;
}

constexpr Token PRE = 1000, SUF = 1001, MID = 1002, REP = 1003, SEP = 1004;

FimSpecial specials(bool rep_sep = true) {
    FimSpecial s;
    s.pre = PRE;
    s.suf = SUF;
    s.mid = MID;
    if (rep_sep) {
        s.rep = REP;
        s.sep = SEP;
    }
    return s;
}

std::vector<Token> concat(std::initializer_list<std::vector<Token>> parts) {
    std::vector<Token> out;
    for (const auto& p : parts) out.insert(out.end(), p.begin(), p.end());
    return out;
}

TEST(Fim, RepoLevelLayout) {
    FimInput in;
    in.prefix = "ab";
    in.suffix = "cd";
    in.filename = "f.py";
    in.repo = "r";
    in.extra = {{"x.py", "X"}, {"y.py", "YY"}};
    const auto p = build_fim_prompt(in, specials(), {}, bytes);
    const auto expected = concat({{REP}, bytes("r\n"), {SEP}, bytes("x.py\n"), bytes("X"), {SEP}, bytes("y.py\n"),
                                  bytes("YY"), {SEP}, bytes("f.py\n"), {PRE}, bytes("ab"), {SUF}, bytes("cd"), {MID}});
    EXPECT_EQ(p.tokens, expected);
    EXPECT_EQ(p.extra_len, 1 + 2 + 1 + 5 + 1 + 1 + 5 + 2u);
    EXPECT_EQ(p.header_len, 6u);
    EXPECT_EQ(p.tokens[p.prefix_begin - 1], PRE);
    EXPECT_EQ(p.prefix_len, 2u);
    EXPECT_EQ(p.tokens[p.suffix_begin - 1], SUF);
    EXPECT_EQ(p.suffix_len, 2u);
    EXPECT_FALSE(p.truncated);
}

TEST(Fim, NoExtraMeansNoRepoHeader) {
    FimInput in;
    in.prefix = "a";
    in.prompt = "b";  // appended to the prefix
    const auto p = build_fim_prompt(in, specials(), {}, bytes);
    EXPECT_EQ(p.tokens, concat({{SEP}, bytes("file\n"), {PRE}, bytes("ab"), {SUF}, {MID}}));
}

TEST(Fim, WithoutSeparatorTokensUsesTextSeparator) {
    FimInput in;
    in.prefix = "p";
    in.extra = {{"x", "X"}};
    const auto p = build_fim_prompt(in, specials(false), {}, bytes);
    const auto sep = bytes("\n\n--- snippet ---\n\n");
    EXPECT_EQ(p.tokens, concat({sep, bytes("X"), {PRE}, bytes("p"), {SUF}, {MID}}));
}

TEST(Fim, BosBeforePrefixMarkerWhenModelAddsIt) {
    FimSpecial s = specials(false);
    s.bos = 7;
    s.add_bos = true;
    FimInput in;
    in.prefix = "p";
    const auto p = build_fim_prompt(in, s, {}, bytes);
    EXPECT_EQ(p.tokens, concat({{7, PRE}, bytes("p"), {SUF}, {MID}}));
}

TEST(Fim, RequiresFimTokens) {
    FimSpecial none;
    EXPECT_THROW(build_fim_prompt({}, none, {}, bytes), std::invalid_argument);
}

TEST(Fim, SectionLimitsKeepTheTextNearTheCursor) {
    FimInput in;
    in.prefix = "0123456789";
    in.suffix = "abcdefghij";
    FimBudget b;
    b.max_prefix = 4;
    b.max_suffix = 3;
    const auto p = build_fim_prompt(in, specials(false), b, bytes);
    EXPECT_EQ(p.tokens, concat({{PRE}, bytes("6789"), {SUF}, bytes("abc"), {MID}}));
    EXPECT_TRUE(p.truncated);
}

TEST(Fim, PrefixLimitKeepsAStableStartWhileTyping) {
    std::string text;
    for (int i = 0; i < 1600; ++i) text += static_cast<char>('a' + (i * 7) % 26);
    FimInput before;
    before.prefix = text.substr(0, 1500);
    FimInput after;
    after.prefix = text.substr(0, 1503);  // three more characters typed
    FimBudget b;
    b.max_prefix = 1024;
    const auto pa = build_fim_prompt(before, specials(false), b, bytes);
    const auto pb = build_fim_prompt(after, specials(false), b, bytes);
    EXPECT_LE(pa.prefix_len, 1024u);
    EXPECT_GT(pa.prefix_len, 1024u - kPrefixDropStep);
    EXPECT_TRUE(pa.truncated);
    // Same first prefix token: everything up to the old [SUF] marker is reusable.
    EXPECT_EQ(common_prefix(pa.tokens, pb.tokens), pa.prefix_begin + pa.prefix_len);
}

TEST(Fim, ExtraContextKeepsTheLastChunksThatFit) {
    FimInput in;
    in.prefix = "p";
    in.extra = {{"1", std::string(50, 'a')}, {"2", std::string(10, 'b')}, {"3", std::string(10, 'c')}};
    FimBudget b;
    b.max_extra = 40;  // room for the repo header and the last two chunks, not the first
    const auto p = build_fim_prompt(in, specials(), b, bytes);
    EXPECT_EQ(std::count(p.tokens.begin(), p.tokens.end(), Token('a')), 0);
    EXPECT_EQ(std::count(p.tokens.begin(), p.tokens.end(), Token('b')), 10);
    EXPECT_EQ(std::count(p.tokens.begin(), p.tokens.end(), Token('c')), 10);
    EXPECT_LE(p.extra_len, 40u);
    EXPECT_TRUE(p.truncated);
}

TEST(Fim, TotalBudgetIsRespected) {
    FimInput in;
    in.prefix = std::string(500, 'p');
    in.suffix = std::string(100, 's');
    in.extra = {{"x", std::string(300, 'x')}};
    FimBudget b;
    b.max_total = 256;
    const auto p = build_fim_prompt(in, specials(), b, bytes);
    EXPECT_LE(p.tokens.size(), 256u);
    EXPECT_EQ(p.tokens.back(), MID);
    EXPECT_GT(p.prefix_len, 0u);
}

// ---- cold-slot shrinking

// Varied prefix text, so a prompt that starts at a different offset does not match by accident.
std::string code_text(size_t n) {
    std::string s;
    for (size_t i = 0; i < n; ++i) s += static_cast<char>('a' + (i * 7) % 26);
    return s;
}

FimPrompt big_prompt(size_t prefix_len, size_t extra_len) {
    FimInput in;
    in.prefix = code_text(prefix_len);
    in.suffix = std::string(40, 's');
    in.extra = {{"x", std::string(extra_len, 'x')}};
    FimBudget b;
    b.max_prefix = 100000;
    b.max_extra = 100000;
    b.max_total = 100000;
    return build_fim_prompt(in, specials(), b, bytes);
}

TEST(FimShrink, UnchangedWhenWithinBudget) {
    const auto p = big_prompt(100, 100);
    EXPECT_EQ(shrink_fim_prompt(p, 0, 10000), p.tokens);
    EXPECT_EQ(shrink_fim_prompt(p, p.tokens.size() - 10, 20), p.tokens);
}

TEST(FimShrink, DropsUncachedExtraContextFirst) {
    const auto p = big_prompt(200, 1000);
    const auto core = p.tokens.size() - p.extra_len;
    const auto s = shrink_fim_prompt(p, 0, core + 10);
    EXPECT_EQ(s.size(), core);
    EXPECT_EQ(std::vector<Token>(p.tokens.begin() + static_cast<long>(p.extra_len), p.tokens.end()), s);
}

TEST(FimShrink, KeepsTheCachedPartOfTheExtraContext) {
    const auto p = big_prompt(200, 1000);
    const size_t cached = 600;  // cache ends inside the extra context
    const auto core = p.tokens.size() - p.extra_len;
    const auto s = shrink_fim_prompt(p, cached, core + 5);
    ASSERT_EQ(s.size(), cached + core);
    EXPECT_TRUE(std::equal(p.tokens.begin(), p.tokens.begin() + static_cast<long>(cached), s.begin()));
    EXPECT_EQ(common_prefix(p.tokens, s), cached);
}

TEST(FimShrink, CutsPrefixInStepsSoTypingKeepsTheCacheValid) {
    const size_t budget = 300;
    const auto a = big_prompt(1000, 0);
    const auto sa = shrink_fim_prompt(a, 0, budget);
    EXPECT_LE(sa.size(), budget);
    EXPECT_EQ(sa.back(), MID);
    EXPECT_NE(std::find(sa.begin(), sa.end(), PRE), sa.end());
    EXPECT_NE(std::find(sa.begin(), sa.end(), SUF), sa.end());
    // The developer types three more characters: the shrunk prompt keeps the same start, so the
    // next request reuses everything the previous one cached up to its [SUF] marker.
    const auto b = big_prompt(1003, 0);
    const auto sb = shrink_fim_prompt(b, 0, budget);
    const size_t sa_suffix_marker = static_cast<size_t>(std::find(sa.begin(), sa.end(), SUF) - sa.begin());
    EXPECT_EQ(common_prefix(sa, sb), sa_suffix_marker);
    EXPECT_GT(sa_suffix_marker, 200u);
}

TEST(FimShrink, TrimsSuffixWhenThePrefixIsGone) {
    FimInput in;
    in.prefix = "pp";
    in.suffix = std::string(500, 's');
    FimBudget b;
    b.max_suffix = 1000;
    const auto p = build_fim_prompt(in, specials(false), b, bytes);
    const auto s = shrink_fim_prompt(p, 0, 100);
    EXPECT_LE(s.size(), 100u);
    EXPECT_EQ(s.front(), PRE);
    EXPECT_EQ(s.back(), MID);
}

TEST(FimShrink, CacheReachingIntoThePrefix) {
    const auto p = big_prompt(1000, 200);
    // Cached up to the middle of the prefix; the rest (500 prefix + suffix) exceeds the budget.
    const size_t cached = p.prefix_begin + 500;
    const auto s = shrink_fim_prompt(p, cached, 200);
    const size_t kept = std::min(cached, p.prefix_begin);
    const size_t eval = s.size() - std::min(common_prefix(p.tokens, s), kept);
    EXPECT_LE(eval, 200u);
    EXPECT_EQ(common_prefix(p.tokens, s), p.prefix_begin) << "extra context and file header stay cached";
}

// The fine-tuning pipeline (finetune/opca_ft/layout.py) builds training prompts with a Python port
// of build_fim_prompt; both are checked against the same golden cases so they cannot drift apart.
TEST(FimLayout, MatchesTheSharedFixture) {
    std::ifstream in(std::string(OPCA_SOURCE_DIR) + "/tests/fixtures/fim_layout.json");
    ASSERT_TRUE(in) << "tests/fixtures/fim_layout.json missing";
    std::stringstream ss;
    ss << in.rdbuf();
    const auto fx = nlohmann::json::parse(ss.str());
    std::map<Token, std::string> names;
    for (const auto& [k, v] : fx["special_names"].items()) names[static_cast<Token>(std::stoi(k))] = v.get<std::string>();
    int n = 0;
    for (const auto& c : fx["cases"]) {
        SCOPED_TRACE(c["name"].get<std::string>());
        FimInput in_;
        const auto& i = c["input"];
        in_.prefix = i["prefix"];
        in_.suffix = i["suffix"];
        in_.prompt = i["prompt"];
        in_.filename = i["filename"];
        in_.repo = i["repo"];
        for (const auto& e : i["extra"]) in_.extra.push_back({e["filename"].get<std::string>(), e["text"].get<std::string>()});
        FimSpecial sp = specials(c["special"]["rep_sep"].get<bool>());
        if (c["special"]["bos"].get<bool>()) {
            sp.bos = 1005;
            sp.add_bos = true;
        }
        FimBudget b;
        b.max_prefix = c["budget"]["max_prefix"];
        b.max_suffix = c["budget"]["max_suffix"];
        b.max_extra = c["budget"]["max_extra"];
        b.max_total = c["budget"]["max_total"];
        const FimPrompt p = build_fim_prompt(in_, sp, b, [](std::string_view s) { return bytes(s); });
        std::string rendered;
        for (Token t : p.tokens) {
            if (const auto it = names.find(t); it != names.end()) rendered += it->second;
            else rendered.push_back(static_cast<char>(t));
        }
        EXPECT_EQ(rendered, c["expected"].get<std::string>());
        EXPECT_EQ(p.tokens.size(), c["token_count"].get<size_t>());
        EXPECT_EQ(p.truncated, c["truncated"].get<bool>());
        const auto& sec = c["sections"];
        EXPECT_EQ(p.extra_len, sec["extra_len"].get<size_t>());
        EXPECT_EQ(p.header_len, sec["header_len"].get<size_t>());
        EXPECT_EQ(p.prefix_begin, sec["prefix_begin"].get<size_t>());
        EXPECT_EQ(p.prefix_len, sec["prefix_len"].get<size_t>());
        EXPECT_EQ(p.suffix_begin, sec["suffix_begin"].get<size_t>());
        EXPECT_EQ(p.suffix_len, sec["suffix_len"].get<size_t>());
        ++n;
    }
    EXPECT_GE(n, 10);
}

}  // namespace
