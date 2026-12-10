#pragma once
// Runs a program as a confined child process: no shell, a minimal environment, its own process
// group (killed as a whole on timeout), resource limits, every inherited descriptor closed, and,
// unless disabled, a seccomp filter that allows Unix sockets only, applied between fork() and
// exec() so the program can never open a network connection. Used for code analyzers that read
// untrusted source code.

#include <cstddef>
#include <string>
#include <vector>

namespace opca::proc {

struct Options {
    std::string cwd;                   // "" = inherit
    std::string input;                 // written to stdin, then stdin is closed
    std::vector<std::string> env;      // "KEY=value"; empty = PATH, HOME=/nonexistent, LC_ALL=C
    size_t max_output = 64u << 20;     // per stream; more is discarded (output_truncated)
    int timeout_ms = 60000;            // wall clock; the process group is killed after it
    int cpu_seconds = 0;               // RLIMIT_CPU, 0 = unlimited
    size_t memory_bytes = 0;           // RLIMIT_AS, 0 = unlimited
    size_t file_bytes = 0;             // RLIMIT_FSIZE, 0 = unlimited
    bool no_network = true;            // seccomp: Unix sockets only
};

struct Result {
    int exit_code = -1;        // -1 when killed by a signal
    int signal = 0;
    bool timed_out = false;
    bool output_truncated = false;
    bool sandboxed = false;    // the network filter was applied in the child
    std::string out;
    std::string err;
    double ms = 0;
};

// Throws std::runtime_error only when the process cannot be started at all.
Result run(const std::vector<std::string>& argv, const Options& opt = {});

}  // namespace opca::proc
