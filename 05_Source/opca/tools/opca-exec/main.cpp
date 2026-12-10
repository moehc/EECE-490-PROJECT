// opca-exec: runs one program confined, for executing untrusted code such as model-generated
// benchmark solutions (M7). Same runner as the review service's analyzers:
//   * a seccomp filter that allows Unix sockets only, applied between fork() and exec(): the program
//     can never open a network connection (no TCP, no UDP, so no DNS either);
//   * its own process group, killed as a whole when the wall-clock limit is reached;
//   * CPU, address-space and file-size limits, no core dumps;
//   * every inherited descriptor closed, a minimal environment (PATH=/usr/bin:/bin, HOME=/nonexistent,
//     LC_ALL=C).
// It refuses to run when the kernel cannot apply the network filter (unless --allow-unconfined).
//
//   opca-exec [--timeout-ms N] [--cpu-s N] [--mem-mb N] [--file-mb N] [--cwd DIR] -- /abs/program [args...]
//
// stdin is passed to the program; its stdout and stderr are copied to ours (up to 16 MiB each).
// Exit status: the program's, or 124 on timeout, 128+N when killed by signal N, 125 when it could not
// be started confined.

#include "opca/common/process.hpp"
#include "opca/common/sandbox.hpp"

#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

namespace {

void usage() {
    std::fputs(
        "usage: opca-exec [--timeout-ms N] [--cpu-s N] [--mem-mb N] [--file-mb N] [--cwd DIR] [--allow-unconfined]\n"
        "                 -- /absolute/program [args...]\n"
        "defaults: --timeout-ms 10000 --cpu-s 10 --mem-mb 2048 --file-mb 64; no network, ever.\n"
        "exit: the program's status, 124 timeout, 128+N killed by signal N, 125 not started.\n",
        stderr);
}

bool number(const std::string& s, long long lo, long long hi, long long& out) {
    if (s.empty() || s.size() > 12) return false;
    char* end = nullptr;
    const long long v = std::strtoll(s.c_str(), &end, 10);
    if (*end != '\0' || v < lo || v > hi) return false;
    out = v;
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    opca::proc::Options o;
    o.timeout_ms = 10000;
    o.cpu_seconds = 10;
    o.memory_bytes = size_t{2048} << 20;
    o.file_bytes = size_t{64} << 20;
    o.max_output = size_t{16} << 20;
    o.no_network = true;
    bool allow_unconfined = false;
    std::vector<std::string> cmd;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        long long v = 0;
        auto value = [&](long long lo, long long hi) {
            if (i + 1 >= argc || !number(argv[i + 1], lo, hi, v)) {
                std::fprintf(stderr, "opca-exec: %s needs a number in [%lld, %lld]\n", a.c_str(), lo, hi);
                std::exit(125);
            }
            ++i;
            return v;
        };
        if (a == "--") {
            cmd.assign(argv + i + 1, argv + argc);
            break;
        } else if (a == "--timeout-ms") {
            o.timeout_ms = static_cast<int>(value(1, 3600000));
        } else if (a == "--cpu-s") {
            o.cpu_seconds = static_cast<int>(value(1, 3600));
        } else if (a == "--mem-mb") {
            o.memory_bytes = static_cast<size_t>(value(16, 1 << 20)) << 20;
        } else if (a == "--file-mb") {
            o.file_bytes = static_cast<size_t>(value(1, 1 << 20)) << 20;
        } else if (a == "--cwd" && i + 1 < argc) {
            o.cwd = argv[++i];
        } else if (a == "--allow-unconfined") {
            allow_unconfined = true;
        } else if (a == "-h" || a == "--help") {
            usage();
            return 0;
        } else {
            usage();
            return 125;
        }
    }
    if (cmd.empty() || cmd[0].empty() || cmd[0][0] != '/') {
        usage();
        return 125;
    }
    if (!opca::sandbox::ChildFilter(opca::sandbox::NetPolicy::UnixOnly, false).supported() && !allow_unconfined) {
        std::fputs("opca-exec: this kernel cannot apply the network filter; refusing to run (--allow-unconfined overrides)\n", stderr);
        return 125;
    }
    std::ios::sync_with_stdio(false);
    if (!::isatty(0)) o.input.assign(std::istreambuf_iterator<char>(std::cin), std::istreambuf_iterator<char>());

    opca::proc::Result r;
    try {
        r = opca::proc::run(cmd, o);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "opca-exec: %s\n", e.what());
        return 125;
    }
    std::fwrite(r.out.data(), 1, r.out.size(), stdout);
    std::fwrite(r.err.data(), 1, r.err.size(), stderr);
    if (!r.sandboxed && !allow_unconfined) {
        std::fputs("opca-exec: the network filter was not applied\n", stderr);
        return 125;
    }
    if (r.timed_out) return 124;
    if (r.signal != 0) return 128 + r.signal;
    return r.exit_code;
}
