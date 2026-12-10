#include "opca/common/fim_text.hpp"
#include "opca/common/metrics.hpp"
#include "opca/common/sha256.hpp"
#include "opca/common/sse.hpp"
#include "opca/common/stats.hpp"
#include "opca/common/utf8.hpp"
#include "test_env.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {

TEST(FimText, PlainQwenTemplate) {
    const auto t = opca::parse_fim_text("<|fim_prefix|>def f(x):\n    <|fim_suffix|>\n    return y\n<|fim_middle|>");
    ASSERT_TRUE(t);
    EXPECT_EQ(t->prefix, "def f(x):\n    ");
    EXPECT_EQ(t->suffix, "\n    return y\n");
    EXPECT_TRUE(t->filename.empty());
    EXPECT_TRUE(t->repo.empty());
    EXPECT_TRUE(t->extra.empty());
}

TEST(FimText, RepoLevelTemplate) {
    const std::string p =
        "<|repo_name|>shop\n<|file_sep|>lib/money.py\ndef cents(x):\n    return round(x * 100)\n"
        "<|file_sep|>lib/cart.py\n<|fim_prefix|>import money\n<|fim_suffix|>\n<|fim_middle|>\n";
    const auto t = opca::parse_fim_text(p);
    ASSERT_TRUE(t);
    EXPECT_EQ(t->repo, "shop");
    EXPECT_EQ(t->filename, "lib/cart.py");
    EXPECT_EQ(t->prefix, "import money\n");
    EXPECT_EQ(t->suffix, "\n");
    ASSERT_EQ(t->extra.size(), 1u);
    EXPECT_EQ(t->extra[0].first, "lib/money.py");
    EXPECT_EQ(t->extra[0].second, "def cents(x):\n    return round(x * 100)\n");
}

TEST(FimText, ContinueMultifileTemplate) {
    // Continue's qwenMultifileFimTemplate: repo name, its snippets, then the current file's header.
    const std::string p =
        "<|repo_name|>shop\n<|file_sep|>lib/money.py\ndef cents(x): ...\n\n<|file_sep|>Untitled.txt\nnotes\n"
        "<|file_sep|>lib/cart.py\n<|fim_prefix|>total = <|fim_suffix|>\n<|fim_middle|>";
    const auto t = opca::parse_fim_text(p);
    ASSERT_TRUE(t);
    EXPECT_EQ(t->repo, "shop");
    EXPECT_EQ(t->filename, "lib/cart.py");
    EXPECT_EQ(t->prefix, "total = ");
    ASSERT_EQ(t->extra.size(), 2u);
    EXPECT_EQ(t->extra[0].second, "def cents(x): ...\n\n");
    EXPECT_EQ(t->extra[1].first, "Untitled.txt");
    // A repo name followed directly by the first file separator.
    const auto u = opca::parse_fim_text("<|repo_name|>shop<|file_sep|>a.py\n<|fim_prefix|>x<|fim_suffix|><|fim_middle|>");
    ASSERT_TRUE(u);
    EXPECT_EQ(u->repo, "shop");
    EXPECT_EQ(u->filename, "a.py");
}

TEST(FimText, TextBeforeTheMarkersStaysInThePrefix) {
    // The current file's text written after its <|file_sep|> header, and stray text before any file.
    auto t = opca::parse_fim_text("<|file_sep|>a.c\nint a;\n<|fim_prefix|>int b<|fim_suffix|>;<|fim_middle|>");
    ASSERT_TRUE(t);
    EXPECT_EQ(t->filename, "a.c");
    EXPECT_EQ(t->prefix, "int a;\nint b");
    t = opca::parse_fim_text("// header\n<|fim_prefix|>x<|fim_suffix|>y<|fim_middle|>");
    ASSERT_TRUE(t);
    EXPECT_EQ(t->prefix, "// header\nx");
}

TEST(FimText, RejectsAnythingElse) {
    EXPECT_FALSE(opca::parse_fim_text("def f(x):"));
    EXPECT_FALSE(opca::parse_fim_text(""));
    EXPECT_FALSE(opca::parse_fim_text("<|fim_prefix|>a<|fim_suffix|>b"));                         // no middle
    EXPECT_FALSE(opca::parse_fim_text("<|fim_prefix|>a<|fim_suffix|>b<|fim_middle|>c"));          // text after middle
    EXPECT_FALSE(opca::parse_fim_text("<|fim_suffix|>b<|fim_prefix|>a<|fim_middle|>"));           // SPM order
    EXPECT_FALSE(opca::parse_fim_text("<|fim_prefix|>a<|fim_prefix|>a<|fim_suffix|>b<|fim_middle|>"));  // duplicated
    EXPECT_FALSE(opca::parse_fim_text("<|fim_prefix|><|fim_middle|>"));                           // no suffix marker
}

TEST(Sse, FramesEachLine) {
    EXPECT_EQ(opca::sse_event("{\"a\":1}"), "data: {\"a\":1}\n\n");
    EXPECT_EQ(opca::sse_event("x\ny"), "data: x\ndata: y\n\n");
}

TEST(Sse, ParserHandlesSplitChunksCrlfAndComments) {
    opca::SseParser p;
    std::vector<std::string> events;
    auto cb = [&](const std::string& d) { events.push_back(d); };
    p.feed(": keep-alive\r\n", cb);
    p.feed("data: hel", cb);
    p.feed("lo\r\n\r\ndata: a\ndata: b\n", cb);
    EXPECT_EQ(events.size(), 1u);
    p.feed("\nevent: ignored\ndata: [DONE]\n\n", cb);
    ASSERT_EQ(events.size(), 3u);
    EXPECT_EQ(events[0], "hello");
    EXPECT_EQ(events[1], "a\nb");
    EXPECT_EQ(events[2], "[DONE]");
}

TEST(Sse, RoundTrip) {
    opca::SseParser p;
    std::string got;
    p.feed(opca::sse_event("line one\nline two"), [&](const std::string& d) { got = d; });
    EXPECT_EQ(got, "line one\nline two");
}

TEST(Utf8, IncompleteTail) {
    EXPECT_EQ(opca::utf8_incomplete_tail("abc"), 0u);
    EXPECT_EQ(opca::utf8_incomplete_tail("a\xC3"), 1u);              // first byte of a 2-byte sequence
    EXPECT_EQ(opca::utf8_incomplete_tail("a\xC3\xA9"), 0u);          // é complete
    EXPECT_EQ(opca::utf8_incomplete_tail("\xE2\x82"), 2u);           // 2 of 3 bytes of €
    EXPECT_EQ(opca::utf8_incomplete_tail("\xF0\x9F\x98"), 3u);       // 3 of 4 bytes of an emoji
    EXPECT_EQ(opca::utf8_incomplete_tail("\xF0\x9F\x98\x80"), 0u);
    EXPECT_EQ(opca::utf8_incomplete_tail(""), 0u);
}

TEST(Utf8, Valid) {
    EXPECT_TRUE(opca::utf8_valid("plain"));
    EXPECT_TRUE(opca::utf8_valid("caf\xC3\xA9 \xE2\x82\xAC"));
    EXPECT_FALSE(opca::utf8_valid("\xC3"));
    EXPECT_FALSE(opca::utf8_valid("\x80"));
    EXPECT_FALSE(opca::utf8_valid("\xE2\x28\xA1"));
}

TEST(Stats, PercentileInterpolates) {
    std::vector<double> v = {1, 2, 3, 4, 5};
    EXPECT_DOUBLE_EQ(opca::stats::percentile(v, 0), 1);
    EXPECT_DOUBLE_EQ(opca::stats::percentile(v, 50), 3);
    EXPECT_DOUBLE_EQ(opca::stats::percentile(v, 100), 5);
    EXPECT_DOUBLE_EQ(opca::stats::percentile(v, 25), 2);
    EXPECT_DOUBLE_EQ(opca::stats::percentile({10, 20}, 50), 15);
    EXPECT_TRUE(std::isnan(opca::stats::percentile({}, 50)));
}

TEST(Stats, Summary) {
    std::vector<double> v;
    for (int i = 1; i <= 100; ++i) v.push_back(i);
    const auto s = opca::stats::summarize(v);
    EXPECT_EQ(s.n, 100u);
    EXPECT_DOUBLE_EQ(s.min, 1);
    EXPECT_DOUBLE_EQ(s.max, 100);
    EXPECT_DOUBLE_EQ(s.mean, 50.5);
    EXPECT_NEAR(s.p95, 95.05, 1e-9);
}

TEST(Sha256, KnownVectors) {
    EXPECT_EQ(opca::sha256_hex(""), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    EXPECT_EQ(opca::sha256_hex("abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
}

TEST(Sha256, FileMatchesString) {
    opca::testing::TempDir dir;
    std::string content(5 * 1024 * 1024 + 7, 'x');  // spans several read blocks
    opca::testing::write_file(dir.file("f.bin"), content);
    EXPECT_EQ(opca::sha256_file(dir.file("f.bin")), opca::sha256_hex(content));
    EXPECT_THROW(opca::sha256_file(dir.file("missing")), std::runtime_error);
}

TEST(Sha256, DigestEqualIsCaseInsensitiveAndLengthStrict) {
    EXPECT_TRUE(opca::digest_equal("ABCdef", "abcDEF"));
    EXPECT_FALSE(opca::digest_equal("abc", "abd"));
    EXPECT_FALSE(opca::digest_equal("abc", "abcd"));
}

TEST(Metrics, RendersPrometheusText) {
    opca::metrics::Registry r;
    r.counter("opca_test_total", "A counter", {{"kind", "a"}}).inc(3);
    r.gauge("opca_test_gauge", "A gauge").set(1.5);
    auto& h = r.histogram("opca_test_seconds", "A histogram", {0.1, 1.0}, {{"model", "m"}});
    h.observe(0.05);
    h.observe(0.5);
    h.observe(5);
    const std::string text = r.render();
    EXPECT_NE(text.find("# TYPE opca_test_total counter\nopca_test_total{kind=\"a\"} 3\n"), std::string::npos);
    EXPECT_NE(text.find("opca_test_gauge 1.5\n"), std::string::npos);
    EXPECT_NE(text.find("opca_test_seconds_bucket{model=\"m\",le=\"0.1\"} 1\n"), std::string::npos);
    EXPECT_NE(text.find("opca_test_seconds_bucket{model=\"m\",le=\"1\"} 2\n"), std::string::npos);
    EXPECT_NE(text.find("opca_test_seconds_bucket{model=\"m\",le=\"+Inf\"} 3\n"), std::string::npos);
    EXPECT_NE(text.find("opca_test_seconds_count{model=\"m\"} 3\n"), std::string::npos);
}

TEST(Metrics, SameNameAndLabelsReturnsSameSeries) {
    opca::metrics::Registry r;
    r.counter("c_total", "c", {{"a", "1"}}).inc();
    r.counter("c_total", "c", {{"a", "1"}}).inc();
    EXPECT_DOUBLE_EQ(r.counter("c_total", "c", {{"a", "1"}}).value(), 2);
    EXPECT_THROW(r.gauge("c_total", "c"), std::logic_error);
}

TEST(Metrics, EscapesLabelValues) {
    EXPECT_EQ(opca::metrics::format_labels({{"p", "a\"b\\c\nd"}}), "{p=\"a\\\"b\\\\c\\nd\"}");
    EXPECT_EQ(opca::metrics::format_labels({}), "");
}

TEST(Metrics, CounterIsThreadSafe) {
    opca::metrics::Registry r;
    auto& c = r.counter("t_total", "t");
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; ++t) {
        threads.emplace_back([&] {
            for (int i = 0; i < 10000; ++i) c.inc();
        });
    }
    for (auto& t : threads) t.join();
    EXPECT_DOUBLE_EQ(c.value(), 40000);
}

}  // namespace
