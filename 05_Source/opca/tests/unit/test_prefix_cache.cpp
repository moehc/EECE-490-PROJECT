#include "opca/inferd/prefix_cache.hpp"

#include <gtest/gtest.h>

namespace {

using namespace opca::inferd;

std::vector<Token> run(Token base, size_t n) {
    std::vector<Token> v;
    for (size_t i = 0; i < n; ++i) v.push_back(base + static_cast<Token>(i));
    return v;
}

std::vector<Token> cat(std::initializer_list<std::vector<Token>> parts) {
    std::vector<Token> out;
    for (const auto& p : parts) out.insert(out.end(), p.begin(), p.end());
    return out;
}

SlotView view(std::string scope, std::vector<Token> cache, int64_t last_used, bool busy = false) {
    SlotView v;
    v.scope = std::move(scope);
    v.cache = std::move(cache);
    v.last_used = last_used;
    v.busy = busy;
    return v;
}

TEST(PrefixCache, CommonPrefix) {
    EXPECT_EQ(common_prefix({1, 2, 3}, {1, 2, 4}), 2u);
    EXPECT_EQ(common_prefix({}, {1}), 0u);
    EXPECT_EQ(common_prefix({1, 2}, {1, 2, 3}), 2u);
}

TEST(PrefixCache, PrefersLongestSharedPrefixInTheSameScope) {
    std::vector<SlotView> slots = {view("a", {1, 2, 3, 4}, 1), view("a", {1, 2, 9}, 2), view("a", {1, 2, 3, 4, 5}, 3, true)};
    const auto c = choose_slot(slots, "a", {1, 2, 3, 4, 5, 6});
    EXPECT_EQ(c.slot, 0);
    EXPECT_EQ(c.n_keep, 4u);
}

TEST(PrefixCache, NeverSharesAcrossScopes) {
    std::vector<SlotView> slots = {view("alice", {1, 2, 3, 4}, 5), view("bob", {7}, 1)};
    const auto c = choose_slot(slots, "carol", {1, 2, 3, 4, 5});
    EXPECT_EQ(c.n_keep, 0u);
    EXPECT_EQ(c.slot, 1) << "least recently used slot is evicted";
}

TEST(PrefixCache, EmptySlotBeforeEvictingACache) {
    std::vector<SlotView> slots = {view("a", {9, 9}, 1), view("", {}, 7)};
    EXPECT_EQ(choose_slot(slots, "a", {1, 2}).slot, 1);
}

TEST(PrefixCache, NoIdleSlot) {
    std::vector<SlotView> slots = {view("a", {}, 1, true)};
    EXPECT_EQ(choose_slot(slots, "a", {1}).slot, -1);
}

TEST(PrefixCache, LastPromptTokenIsAlwaysEvaluated) {
    std::vector<SlotView> slots = {view("a", {1, 2, 3}, 1)};
    EXPECT_EQ(choose_slot(slots, "a", {1, 2, 3}).n_keep, 2u);
}

TEST(CacheReuse, MovesAChunkThatShiftedLeft) {
    const auto H = run(100, 10), X = run(1000, 50), Y = run(2000, 80), Z = run(3000, 5);
    const auto cache = cat({H, X, Y});
    const auto prompt = cat({H, Y, Z});
    const auto plan = plan_cache_reuse(cache, prompt, 10, 32);
    ASSERT_EQ(plan.moves.size(), 1u);
    EXPECT_EQ(plan.moves[0].from, 60u);
    EXPECT_EQ(plan.moves[0].to, 10u);
    EXPECT_EQ(plan.moves[0].n, 80u);
    EXPECT_EQ(plan.n_past, 90u);
}

TEST(CacheReuse, ShortRunsAreNotWorthMoving) {
    const auto H = run(100, 10), X = run(1000, 50), Y = run(2000, 20);
    const auto plan = plan_cache_reuse(cat({H, X, Y}), cat({H, Y, run(3000, 3)}), 10, 32);
    EXPECT_TRUE(plan.moves.empty());
    EXPECT_EQ(plan.n_past, 10u);
}

TEST(CacheReuse, LeavesTheLastPromptTokenToEvaluate) {
    const auto X = run(1000, 5), Y = run(2000, 40);
    const auto plan = plan_cache_reuse(cat({X, Y}), Y, 0, 8);
    ASSERT_EQ(plan.moves.size(), 1u);
    EXPECT_EQ(plan.moves[0].n, 39u);
    EXPECT_EQ(plan.n_past, 39u);
}

TEST(CacheReuse, DisabledWithZeroChunk) {
    const auto plan = plan_cache_reuse(run(1, 100), run(1, 100), 3, 0);
    EXPECT_TRUE(plan.moves.empty());
    EXPECT_EQ(plan.n_past, 3u);
}

}  // namespace
