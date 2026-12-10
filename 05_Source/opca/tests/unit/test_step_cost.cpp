#include "opca/inferd/step_cost.hpp"

#include <gtest/gtest.h>

#include <limits>

namespace {

using opca::inferd::StepCost;

TEST(StepCost, FallbackBeforeAnyStep) {
    StepCost c;
    EXPECT_FALSE(c.fitted());
    EXPECT_EQ(c.per_token_ms(), 0.0);
    EXPECT_EQ(c.tokens_within(100, 77), 77u);
}

TEST(StepCost, SeparatesTheFixedAndPerTokenCost) {
    StepCost c;
    // 20 ms to read the weights, 0.5 ms per token: decode steps of 1-4 tokens and prompt chunks.
    for (int i = 0; i < 40; ++i) {
        const double tokens = (i % 4 == 0) ? 256.0 + i : 1.0 + i % 4;
        c.observe(tokens, 20.0 + 0.5 * tokens);
    }
    ASSERT_TRUE(c.fitted());
    EXPECT_NEAR(c.fixed_ms(), 20.0, 1e-6);
    EXPECT_NEAR(c.per_token_ms(), 0.5, 1e-9);
    EXPECT_EQ(c.tokens_within(100, 0), 160u);
    EXPECT_EQ(c.tokens_within(15, 99), 0u) << "the weights alone take longer than 15 ms";
}

TEST(StepCost, SameSizeStepsGiveTheAverage) {
    StepCost c;
    for (int i = 0; i < 10; ++i) c.observe(100, 50);
    EXPECT_FALSE(c.fitted());
    EXPECT_NEAR(c.per_token_ms(), 0.5, 1e-9);
    EXPECT_EQ(c.tokens_within(100, 0), 200u);
}

TEST(StepCost, FollowsAChangeOfSpeed) {
    StepCost c;
    for (int i = 0; i < 50; ++i) c.observe(i % 2 ? 300 : 2, i % 2 ? 20 + 0.5 * 300 : 21);
    for (int i = 0; i < 400; ++i) c.observe(i % 2 ? 300 : 2, i % 2 ? 10 + 0.25 * 300 : 10.5);
    EXPECT_NEAR(c.per_token_ms(), 0.25, 0.01);
    EXPECT_NEAR(c.fixed_ms(), 10.0, 0.5);
}

TEST(StepCost, IgnoresInvalidSteps) {
    StepCost c;
    c.observe(0, 10);
    c.observe(10, 0);
    c.observe(10, std::numeric_limits<double>::infinity());
    EXPECT_EQ(c.tokens_within(100, 5), 5u);
}

}  // namespace
