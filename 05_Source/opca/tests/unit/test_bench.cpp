#include "opca/bench/corpus.hpp"
#include "opca/bench/report.hpp"

#include <gtest/gtest.h>

namespace {

using namespace opca::bench;

TEST(BenchCorpus, BuiltinFiles) {
    const auto& files = builtin_corpus();
    ASSERT_EQ(files.size(), 4u);
    for (const auto& f : files) {
        EXPECT_FALSE(f.name.empty());
        EXPECT_GT(f.text.size(), 3000u) << f.name;
    }
}

TEST(BenchCorpus, TypingPositionsFollowWords) {
    const std::string text = "int a = 1;\n  return a;\n";
    const auto pos = typing_positions(text, 0, 100);
    ASSERT_EQ(pos.size(), 6u);
    EXPECT_EQ(text.substr(0, pos[0]), "int");
    EXPECT_EQ(text.substr(0, pos[3]), "int a = 1;");
    EXPECT_EQ(text.substr(0, pos[4]), "int a = 1;\n  return");
    EXPECT_EQ(typing_positions(text, 0, 2).size(), 2u);
}

TEST(BenchCorpus, StartIsAtALineBeginningInTheMiddle) {
    const auto& text = builtin_corpus()[0].text;
    for (uint64_t seed = 0; seed < 20; ++seed) {
        const size_t s = typing_start(text, seed);
        EXPECT_TRUE(s == 0 || text[s - 1] == '\n');
        EXPECT_LT(s, text.size() * 3 / 4);
    }
}

TEST(BenchCorpus, LineIndent) {
    const std::string text = "a\n    b = 1\n\tc\n";
    EXPECT_EQ(line_indent(text, 0), 0);
    EXPECT_EQ(line_indent(text, 7), 4);
    EXPECT_EQ(line_indent(text, 13), 4);
}

Sample ok(double ttft, double total, int tokens, int n_predict, double tps = 0) {
    Sample s;
    s.ok = true;
    s.status = 200;
    s.ttft_ms = ttft;
    s.total_ms = total;
    s.tokens = tokens;
    s.n_predict = n_predict;
    s.decode_tps = tps;
    return s;
}

TEST(BenchReport, TargetsPassAndFail) {
    std::vector<Sample> fim, chat;
    for (int i = 0; i < 100; ++i) fim.push_back(ok(50 + i, 200 + i, 30, 64));
    for (int i = 0; i < 10; ++i) chat.push_back(ok(300, 5000, 256, 256, 30 + i));
    Targets t;
    auto checks = check_targets(fim, chat, t);
    ASSERT_EQ(checks.size(), 3u);
    for (const auto& c : checks) {
        EXPECT_TRUE(c.evaluated);
        EXPECT_TRUE(c.pass) << c.name << " measured " << c.measured;
    }
    t.ttft_p95_ms = 100;  // p95 of 50..149 is ~144
    t.chat_tps = 35;
    checks = check_targets(fim, chat, t);
    EXPECT_FALSE(checks[0].pass);
    EXPECT_TRUE(checks[1].pass);
    EXPECT_FALSE(checks[2].pass);
}

TEST(BenchReport, LongCompletionsDoNotCountForThe64TokenTarget) {
    std::vector<Sample> fim = {ok(50, 2000, 128, 128)};
    const auto checks = check_targets(fim, {}, Targets{});
    EXPECT_TRUE(checks[0].evaluated);
    EXPECT_FALSE(checks[1].evaluated);
    EXPECT_FALSE(checks[2].evaluated);
}

TEST(BenchReport, DescribeCountsErrorsAndCache) {
    std::vector<Sample> v = {ok(10, 20, 5, 64), ok(12, 22, 7, 64)};
    v[0].prompt_tokens = 100;
    v[0].cached_tokens = 90;
    v[1].prompt_tokens = 100;
    v[1].cached_tokens = 10;
    Sample bad;
    bad.status = 503;
    bad.error = "busy";
    v.push_back(bad);
    const auto j = describe(v, 2.0);
    EXPECT_EQ(j["requests"], 3);
    EXPECT_EQ(j["ok"], 2);
    EXPECT_EQ(j["errors"]["503 busy"], 1);
    EXPECT_DOUBLE_EQ(j["cached_fraction"].get<double>(), 0.5);
    EXPECT_EQ(j["generated_tokens_total"], 12);
    EXPECT_DOUBLE_EQ(j["aggregate_tokens_per_s"].get<double>(), 6.0);
    EXPECT_FALSE(format_text({{"fim", j}}).empty());
}

}  // namespace
