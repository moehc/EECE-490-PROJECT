#pragma once
// Process hardening shared by the services. Both layers are installed after the listening socket
// exists and before any request is handled.
//
// 1. seccomp network filter (every thread, SECCOMP_FILTER_FLAG_TSYNC, after PR_SET_NO_NEW_PRIVS):
//    - NetPolicy::UnixOnly (opca-inferd): socket() is allowed for AF_UNIX only. No TCP, UDP, raw,
//      netlink or packet socket can be created, so no outbound connection is possible at all.
//    - NetPolicy::UnixAndTcp (opca-gatewayd, which must reach its backends): AF_UNIX plus
//      AF_INET/AF_INET6 *stream* sockets with protocol 0 or TCP. No UDP (so no DNS lookups after
//      start-up and no datagram telemetry), no raw, netlink or packet sockets.
//    - Both: io_uring_setup/enter/register fail with EPERM (io_uring operations bypass seccomp) and
//      system calls from another ABI (x32, i386 on x86_64) are refused.
//    kill_on_violation (tests, "strict" mode): a violation kills the process with SIGSYS instead of
//    failing the call, so a process that survives proves no attempt was made.
//
// 2. Landlock TCP port rules (Linux >= 6.7, Landlock ABI >= 4; restrict_tcp_ports): TCP connect()
//    only to the listed ports and bind() only to the listed ports. Landlock rules apply to the
//    calling thread and the threads it creates afterwards, so call it before starting any thread.
//    Port rules do not name hosts: pair them with the container network policy (deploy/), which
//    pins the backend addresses.

#include <cstdint>
#include <string>
#include <vector>

namespace opca::sandbox {

enum class NetPolicy { UnixOnly, UnixAndTcp };

// How strictly a service applies the sandbox (config key security.sandbox / security.seccomp):
//   off          nothing is installed
//   best_effort  installed when the kernel supports it, a warning otherwise
//   required     the service refuses to start if the seccomp filter cannot be installed (default)
//   strict       like required, and violations kill the process
enum class Mode { Off, BestEffort, Required, Strict };

// Parses off | best_effort | required | strict. Returns false for anything else.
bool parse_mode(const std::string& text, Mode& out);
const char* mode_name(Mode mode);

struct Result {
    bool installed = false;
    bool unsupported = false;  // the kernel or architecture lacks the feature (vs. a real failure)
    std::string detail;
};

Result install_network_filter(NetPolicy policy, bool kill_on_violation = false);

Result restrict_tcp_ports(const std::vector<uint16_t>& connect_ports, const std::vector<uint16_t>& bind_ports);

// The Landlock ABI version of the running kernel (0 if Landlock is unavailable).
int landlock_abi();

// A seccomp network filter built in advance, for a child process between fork() and exec():
// apply() makes only system calls (no allocation), so it is safe in a forked child of a
// multi-threaded parent. Analyzers in the review service run under NetPolicy::UnixOnly.
class ChildFilter {
public:
    ChildFilter(NetPolicy policy, bool kill_on_violation);
    // PR_SET_NO_NEW_PRIVS + the filter for the calling thread. Returns false on failure.
    bool apply() const noexcept;
    bool supported() const { return !program_.empty(); }

private:
    std::vector<uint64_t> program_;  // struct sock_filter instructions, 8 bytes each
};

}  // namespace opca::sandbox
