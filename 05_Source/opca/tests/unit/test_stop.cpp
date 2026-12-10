#include "opca/inferd/stop.hpp"

#include <gtest/gtest.h>

namespace {

using opca::inferd::StopController;
using opca::inferd::StopRules;
using Clock = StopController::Clock;
using std::chrono::milliseconds;

const Clock::time_point t0{};

StopRules words(std::vector<std::string> w) {
    StopRules r;
    r.stop_strings = std::move(w);
    return r;
}

TEST(Stop, StopStringAcrossChunks) {
    StopController c(words({"\n\n"}));
    auto r = c.feed("abc\n", t0, t0);
    EXPECT_EQ(r.emit, "abc");  // "\n" might start the stop string: held back
    EXPECT_FALSE(r.stop);
    r = c.feed("\nxyz", t0, t0);
    EXPECT_TRUE(r.stop);
    EXPECT_EQ(r.reason, "word");
    EXPECT_EQ(r.emit, "");
}

TEST(Stop, EarliestStopStringWins) {
    StopController c(words({"END", "x"}));
    auto r = c.feed("abxcEND", t0, t0);
    EXPECT_TRUE(r.stop);
    EXPECT_EQ(r.emit, "ab");
}

TEST(Stop, HeldBackTextIsReleasedWhenItCannotMatch) {
    StopController c(words({"END"}));
    EXPECT_EQ(c.feed("aE", t0, t0).emit, "a");
    auto r = c.feed("Nope", t0, t0);
    EXPECT_FALSE(r.stop);
    EXPECT_EQ(r.emit, "ENope");
}

TEST(Stop, FlushReleasesHeldText) {
    StopController c(words({"END"}));
    EXPECT_EQ(c.feed("xE", t0, t0).emit, "x");
    EXPECT_EQ(c.flush(), "E");
}

TEST(Stop, EmptyStopStringsAreIgnored) {
    StopController c(words({""}));
    auto r = c.feed("text", t0, t0);
    EXPECT_FALSE(r.stop);
    EXPECT_EQ(r.emit, "text");
}

StopRules indent(int n) {
    StopRules r;
    r.n_indent = n;
    return r;
}

TEST(Stop, DedentedLineEndsTheCompletion) {
    StopController c(indent(4));
    auto r = c.feed("x = 1\n    y = 2\n", t0, t0);
    EXPECT_FALSE(r.stop);
    EXPECT_EQ(r.emit, "x = 1\n    y = 2");  // the new line's indentation is not known yet
    r = c.feed("z = 3\n", t0, t0);
    EXPECT_TRUE(r.stop);
    EXPECT_EQ(r.reason, "indent");
    EXPECT_EQ(r.emit, "");
}

TEST(Stop, BlankLinesDoNotEndTheCompletion) {
    StopController c(indent(4));
    auto r = c.feed("a\n\n    b", t0, t0);
    EXPECT_FALSE(r.stop);
    EXPECT_EQ(r.emit, "a\n\n    b");
}

TEST(Stop, UndecidedWhitespaceLineIsDroppedAtTheEnd) {
    StopController c(indent(4));
    EXPECT_EQ(c.feed("a\n  ", t0, t0).emit, "a");
    EXPECT_EQ(c.flush(), "");
}

TEST(Stop, TimeCapStopsAtALineBreak) {
    StopRules r;
    r.t_max_predict_ms = 100;
    StopController c(r);
    auto x = c.feed("abc", t0 + milliseconds(150), t0);
    EXPECT_FALSE(x.stop) << "no line break yet: keep going";
    EXPECT_EQ(x.emit, "abc");
    x = c.feed("de\nfg", t0 + milliseconds(160), t0);
    EXPECT_TRUE(x.stop);
    EXPECT_EQ(x.reason, "time");
    EXPECT_EQ(x.emit, "de");
}

TEST(Stop, TimeCapNotReached) {
    StopRules r;
    r.t_max_predict_ms = 100;
    StopController c(r);
    auto x = c.feed("a\nb\n", t0 + milliseconds(50), t0);
    EXPECT_FALSE(x.stop);
    EXPECT_EQ(x.emit, "a\nb\n");
}

}  // namespace
