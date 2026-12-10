#include "opca/gateway/limiter.hpp"

#include <gtest/gtest.h>

#include <optional>

namespace {

using namespace opca::gateway;
using namespace std::chrono_literals;

Config config(int rpm, int completion_tpm, int prompt_tpm, int concurrent) {
    Config c;
    c.limits.requests_per_minute = rpm;
    c.limits.completion_tokens_per_minute = completion_tpm;
    c.limits.prompt_tokens_per_minute = prompt_tpm;
    c.limits.max_concurrent = concurrent;
    return c;
}

TEST(Limiter, RequestBucketRefillsOverTime) {
    const Config c = config(60, 0, 0, 100);  // one request per second, burst 60
    Limiter l(c);
    const auto t0 = Limiter::Clock::now();
    Limiter::Rejection why;
    for (int i = 0; i < 60; ++i) ASSERT_TRUE(l.admit("alice", why, t0)) << i;
    EXPECT_FALSE(l.admit("alice", why, t0));
    EXPECT_EQ(why.reason, "requests");
    EXPECT_EQ(why.retry_after_s, 1);
    EXPECT_TRUE(l.admit("bob", why, t0));       // buckets are per user
    EXPECT_TRUE(l.admit("alice", why, t0 + 1s));  // one second refills one request
    EXPECT_FALSE(l.admit("alice", why, t0 + 1s));
}

TEST(Limiter, ConcurrencyIsReleasedWithTheLease) {
    const Config c = config(1000, 0, 0, 2);
    Limiter l(c);
    Limiter::Rejection why;
    std::optional<Limiter::Lease> a(l.admit("alice", why));
    std::optional<Limiter::Lease> b(l.admit("alice", why));
    ASSERT_TRUE(*a && *b);
    EXPECT_EQ(l.in_flight("alice"), 2);
    EXPECT_FALSE(l.admit("alice", why));
    EXPECT_EQ(why.reason, "concurrency");
    a.reset();
    EXPECT_EQ(l.in_flight("alice"), 1);
    EXPECT_TRUE(l.admit("alice", why));  // a temporary lease, released at once
    EXPECT_EQ(l.in_flight("alice"), 1);
}

TEST(Limiter, TokenDebtBlocksUntilRefilled) {
    const Config c = config(1000, 600, 0, 10);  // 10 completion tokens per second, burst 600
    Limiter l(c);
    const auto t0 = Limiter::Clock::now();
    Limiter::Rejection why;
    ASSERT_TRUE(l.admit("alice", why, t0));
    l.charge("alice", 5000, 700, t0);  // 100 tokens of debt; prompt tokens are unlimited here
    EXPECT_FALSE(l.admit("alice", why, t0));
    EXPECT_EQ(why.reason, "completion_tokens");
    EXPECT_EQ(why.retry_after_s, 11);  // 100 debt + 1 at 10/s
    EXPECT_FALSE(l.admit("alice", why, t0 + 10s));
    EXPECT_TRUE(l.admit("alice", why, t0 + 11s));
}

TEST(Limiter, PromptTokenBucketAndUnknownCounts) {
    const Config c = config(1000, 0, 60, 10);
    Limiter l(c);
    const auto t0 = Limiter::Clock::now();
    Limiter::Rejection why;
    l.charge("alice", -1, -1, t0);  // unknown counts are ignored
    EXPECT_TRUE(l.admit("alice", why, t0));
    l.charge("alice", 61, 1000000, t0);  // completion tokens unlimited
    EXPECT_FALSE(l.admit("alice", why, t0));
    EXPECT_EQ(why.reason, "prompt_tokens");
}

TEST(Limiter, RetryAfterIsCapped) {
    const Config c = config(1, 0, 0, 10);
    Limiter l(c);
    const auto t0 = Limiter::Clock::now();
    Limiter::Rejection why;
    ASSERT_TRUE(l.admit("alice", why, t0));
    ASSERT_FALSE(l.admit("alice", why, t0));
    EXPECT_EQ(why.retry_after_s, 60);
}

TEST(Limiter, PerUserOverrides) {
    Config c = config(1, 0, 0, 10);
    Limits vip = c.limits;
    vip.requests_per_minute = 3;
    c.user_limits["vip"] = vip;
    Limiter l(c);
    const auto t0 = Limiter::Clock::now();
    Limiter::Rejection why;
    for (int i = 0; i < 3; ++i) EXPECT_TRUE(l.admit("vip", why, t0));
    EXPECT_FALSE(l.admit("vip", why, t0));
    EXPECT_TRUE(l.admit("pleb", why, t0));
    EXPECT_FALSE(l.admit("pleb", why, t0));
}

}  // namespace
