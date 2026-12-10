// The confined child-process runner used for analyzers.

#include "opca/common/process.hpp"
#include "opca/common/sandbox.hpp"
#include "test_env.hpp"

#include <gtest/gtest.h>

#include <unistd.h>

namespace {

using namespace opca;

bool have(const char* p) { return ::access(p, X_OK) == 0; }

TEST(Process, CapturesOutputExitCodeAndStdin) {
    const auto r = proc::run({"/bin/sh", "-c", "cat; echo err >&2; exit 3"}, {.input = "hello"});
    EXPECT_EQ(r.exit_code, 3);
    EXPECT_EQ(r.out, "hello");
    EXPECT_EQ(r.err, "err\n");
    EXPECT_FALSE(r.timed_out);
}

TEST(Process, MinimalEnvironmentAndWorkingDirectory) {
    opca::testing::TempDir dir;
    ::setenv("OPCA_TEST_LEAK", "secret-value", 1);
    const auto r = proc::run({"/bin/sh", "-c", "env; pwd"}, {.cwd = dir.path()});
    ::unsetenv("OPCA_TEST_LEAK");
    EXPECT_EQ(r.out.find("OPCA_TEST_LEAK"), std::string::npos) << "the service's environment must not reach the child";
    EXPECT_NE(r.out.find("HOME=/nonexistent"), std::string::npos);
    EXPECT_NE(r.out.find(dir.path()), std::string::npos);
}

TEST(Process, TimeoutKillsTheWholeProcessGroup) {
    const auto t0 = std::chrono::steady_clock::now();
    const auto r = proc::run({"/bin/sh", "-c", "sleep 30 & sleep 30; echo done"}, {.timeout_ms = 300});
    EXPECT_TRUE(r.timed_out);
    EXPECT_LT(std::chrono::steady_clock::now() - t0, std::chrono::seconds(5));
    EXPECT_EQ(r.out.find("done"), std::string::npos);
}

TEST(Process, OutputIsCappedAndLimitsApply) {
    const auto big = proc::run({"/bin/sh", "-c", "head -c 3000000 /dev/zero"}, {.max_output = 1000});
    EXPECT_TRUE(big.output_truncated);
    EXPECT_EQ(big.out.size(), 1000u);
    const auto fsz = proc::run({"/bin/sh", "-c", "head -c 100000 /dev/zero > big.bin"},
                               {.cwd = opca::testing::TempDir().path(), .file_bytes = 4096});
    EXPECT_NE(fsz.exit_code, 0);  // SIGXFSZ or a write error: the file limit holds
}

TEST(Process, ChildrenCannotOpenNetworkSockets) {
    if (!sandbox::ChildFilter(sandbox::NetPolicy::UnixOnly, false).supported()) GTEST_SKIP();
    if (!have("/usr/bin/python3")) GTEST_SKIP() << "python3 is needed to try a socket";
    const char* code = "import socket\ntry:\n    socket.socket(socket.AF_INET, socket.SOCK_STREAM)\n    print('open')\nexcept OSError as e:\n    print('blocked', e.errno)\n";
    const auto r = proc::run({"/usr/bin/python3", "-I", "-c", code});
    EXPECT_TRUE(r.sandboxed);
    EXPECT_NE(r.out.find("blocked"), std::string::npos) << r.out << r.err;
    const auto open = proc::run({"/usr/bin/python3", "-I", "-c", code}, {.no_network = false});
    EXPECT_FALSE(open.sandboxed);
    EXPECT_NE(open.out.find("open"), std::string::npos) << open.out << open.err;
}

TEST(Process, MissingProgramsThrow) { EXPECT_THROW(proc::run({"/nonexistent/tool"}), std::runtime_error); }

}  // namespace
