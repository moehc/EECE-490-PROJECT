// The seccomp filter is tested in forked children so the test process itself stays unrestricted.

#include "opca/common/sandbox.hpp"

#include <gtest/gtest.h>

#include <cerrno>
#include <csignal>
#include <cstdlib>
#include <sys/socket.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <netinet/in.h>
#include <unistd.h>

namespace {

using opca::sandbox::NetPolicy;

opca::sandbox::Result install_network_filter(bool kill) {
    return opca::sandbox::install_network_filter(NetPolicy::UnixOnly, kill);
}

// Exit codes from the child.
enum : int { kOk = 0, kUnsupported = 10, kInstallFailed = 11, kInetAllowed = 20, kInet6Allowed = 21,
             kNetlinkAllowed = 22, kPacketAllowed = 23, kUnixBlocked = 24, kIoUringAllowed = 25, kWrongErrno = 26 };

int filter_child() {
    const auto r = install_network_filter(false);
    if (!r.installed) return r.unsupported ? kUnsupported : kInstallFailed;
    errno = 0;
    if (::socket(AF_INET, SOCK_STREAM, 0) >= 0) return kInetAllowed;
    if (errno != EAFNOSUPPORT) return kWrongErrno;
    if (::socket(AF_INET6, SOCK_DGRAM, 0) >= 0) return kInet6Allowed;
    if (::socket(AF_NETLINK, SOCK_RAW, 0) >= 0) return kNetlinkAllowed;
    if (::socket(AF_PACKET, SOCK_RAW, 0) >= 0) return kPacketAllowed;
    const int u = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (u < 0) return kUnixBlocked;
    ::close(u);
    if (::syscall(SYS_io_uring_setup, 8, nullptr) >= 0 || errno != EPERM) return kIoUringAllowed;
    return kOk;
}

int run_child(int (*fn)()) {
    const pid_t pid = ::fork();
    if (pid == 0) ::_exit(fn());
    int status = 0;
    ::waitpid(pid, &status, 0);
    return status;
}

TEST(Seccomp, BlocksEveryNetworkSocketFamilyButUnix) {
    const int status = run_child(filter_child);
    ASSERT_TRUE(WIFEXITED(status));
    if (WEXITSTATUS(status) == kUnsupported) GTEST_SKIP() << "seccomp is not available on this kernel";
    EXPECT_EQ(WEXITSTATUS(status), kOk);
}

int kill_child() {
    const auto r = install_network_filter(true);
    if (!r.installed) return r.unsupported ? kUnsupported : kInstallFailed;
    (void)::socket(AF_INET, SOCK_STREAM, 0);  // must not return
    return kInetAllowed;
}

TEST(Seccomp, StrictModeKillsOnTheFirstAttempt) {
    const int status = run_child(kill_child);
    if (WIFEXITED(status) && WEXITSTATUS(status) == kUnsupported) GTEST_SKIP() << "seccomp is not available";
    ASSERT_TRUE(WIFSIGNALED(status)) << "exit status " << (WIFEXITED(status) ? WEXITSTATUS(status) : -1);
    EXPECT_EQ(WTERMSIG(status), SIGSYS);
}

int allowed_child() {
    const auto r = install_network_filter(true);
    if (!r.installed) return r.unsupported ? kUnsupported : kInstallFailed;
    int fds[2];
    if (::socketpair(AF_UNIX, SOCK_STREAM, 0, fds) != 0) return kUnixBlocked;
    ::close(fds[0]);
    ::close(fds[1]);
    return kOk;
}

TEST(Seccomp, StrictModeAllowsLocalIpc) {
    const int status = run_child(allowed_child);
    ASSERT_TRUE(WIFEXITED(status));
    if (WEXITSTATUS(status) == kUnsupported) GTEST_SKIP() << "seccomp is not available";
    EXPECT_EQ(WEXITSTATUS(status), kOk);
}


// ---- gateway policy: unix + TCP only ----

enum : int { kTcpBlocked = 30, kTcp6Blocked = 31, kUdpAllowed = 32, kRawAllowed = 33, kSctpAllowed = 34 };

int tcp_policy_child() {
    // IPv6 may be compiled out or disabled (containers); only check it where it exists.
    const int probe6 = ::socket(AF_INET6, SOCK_STREAM, 0);
    const bool have_ipv6 = probe6 >= 0;
    if (have_ipv6) ::close(probe6);
    const auto r = opca::sandbox::install_network_filter(NetPolicy::UnixAndTcp, false);
    if (!r.installed) return r.unsupported ? kUnsupported : kInstallFailed;
    const int t4 = ::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC | SOCK_NONBLOCK, 0);
    if (t4 < 0) return kTcpBlocked;
    ::close(t4);
    if (have_ipv6) {
        const int t6 = ::socket(AF_INET6, SOCK_STREAM, IPPROTO_TCP);
        if (t6 < 0) return kTcp6Blocked;
        ::close(t6);
    }
    errno = 0;
    if (::socket(AF_INET, SOCK_DGRAM, 0) >= 0) return kUdpAllowed;  // no DNS, no datagram telemetry
    if (errno != EAFNOSUPPORT) return kWrongErrno;
    if (::socket(AF_INET6, SOCK_DGRAM | SOCK_CLOEXEC, IPPROTO_UDP) >= 0) return kUdpAllowed;
    if (::socket(AF_INET, SOCK_RAW, IPPROTO_ICMP) >= 0) return kRawAllowed;
    if (::socket(AF_INET, SOCK_STREAM, 132 /* IPPROTO_SCTP */) >= 0) return kSctpAllowed;
    if (::socket(AF_NETLINK, SOCK_RAW, 0) >= 0) return kNetlinkAllowed;
    if (::socket(AF_PACKET, SOCK_RAW, 0) >= 0) return kPacketAllowed;
    const int u = ::socket(AF_UNIX, SOCK_DGRAM, 0);
    if (u < 0) return kUnixBlocked;
    ::close(u);
    if (::syscall(SYS_io_uring_setup, 8, nullptr) >= 0 || errno != EPERM) return kIoUringAllowed;
    return kOk;
}

TEST(Seccomp, GatewayPolicyAllowsTcpStreamsOnly) {
    const int status = run_child(tcp_policy_child);
    ASSERT_TRUE(WIFEXITED(status));
    if (WEXITSTATUS(status) == kUnsupported) GTEST_SKIP() << "seccomp is not available on this kernel";
    EXPECT_EQ(WEXITSTATUS(status), kOk);
}

TEST(Sandbox, ParsesModes) {
    opca::sandbox::Mode m{};
    EXPECT_TRUE(opca::sandbox::parse_mode("strict", m));
    EXPECT_EQ(m, opca::sandbox::Mode::Strict);
    EXPECT_STREQ(opca::sandbox::mode_name(m), "strict");
    EXPECT_TRUE(opca::sandbox::parse_mode("best_effort", m));
    EXPECT_EQ(m, opca::sandbox::Mode::BestEffort);
    EXPECT_FALSE(opca::sandbox::parse_mode("on", m));
}

// ---- Landlock TCP port rules ----

enum : int { kListenFailed = 40, kAllowedRefused = 41, kOtherPortAllowed = 42, kBindAllowed = 43, kWrongLandlockErrno = 44 };

int listener(uint16_t& port) {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    socklen_t len = sizeof a;
    if (fd < 0 || ::bind(fd, reinterpret_cast<sockaddr*>(&a), sizeof a) != 0 || ::listen(fd, 4) != 0 ||
        ::getsockname(fd, reinterpret_cast<sockaddr*>(&a), &len) != 0) {
        return -1;
    }
    port = ntohs(a.sin_port);
    return fd;
}

int connect_to(uint16_t port) {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port = htons(port);
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    const int rc = ::connect(fd, reinterpret_cast<sockaddr*>(&a), sizeof a);
    const int err = errno;
    ::close(fd);
    errno = err;
    return rc;
}

int landlock_child() {
    uint16_t allowed = 0;
    uint16_t other = 0;
    if (listener(allowed) < 0 || listener(other) < 0) return kListenFailed;
    const auto r = opca::sandbox::restrict_tcp_ports({allowed}, {});
    if (!r.installed) return r.unsupported ? kUnsupported : kInstallFailed;
    if (connect_to(allowed) != 0) return kAllowedRefused;
    if (connect_to(other) == 0) return kOtherPortAllowed;
    if (errno != EACCES) return kWrongLandlockErrno;
    uint16_t again = 0;
    if (listener(again) >= 0) return kBindAllowed;  // binding a new port is refused too
    return kOk;
}

TEST(Landlock, TcpConnectOnlyToAllowedPorts) {
    const int status = run_child(landlock_child);
    ASSERT_TRUE(WIFEXITED(status));
    if (WEXITSTATUS(status) == kUnsupported) GTEST_SKIP() << "Landlock network rules need Linux >= 6.7";
    EXPECT_EQ(WEXITSTATUS(status), kOk);
}

}  // namespace
