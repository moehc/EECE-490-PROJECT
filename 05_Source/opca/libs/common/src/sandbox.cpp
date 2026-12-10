#include "opca/common/sandbox.hpp"

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__linux__)
#include <linux/audit.h>
#include <linux/filter.h>
#include <linux/landlock.h>
#include <linux/seccomp.h>
#include <netinet/in.h>
#include <sys/prctl.h>
#include <sys/socket.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace opca::sandbox {

bool parse_mode(const std::string& text, Mode& out) {
    if (text == "off") out = Mode::Off;
    else if (text == "best_effort") out = Mode::BestEffort;
    else if (text == "required") out = Mode::Required;
    else if (text == "strict") out = Mode::Strict;
    else return false;
    return true;
}

const char* mode_name(Mode mode) {
    switch (mode) {
        case Mode::Off: return "off";
        case Mode::BestEffort: return "best_effort";
        case Mode::Required: return "required";
        case Mode::Strict: return "strict";
    }
    return "?";
}

#if defined(__linux__) && (defined(__x86_64__) || defined(__aarch64__))

namespace {

#if defined(__x86_64__)
constexpr uint32_t kArch = AUDIT_ARCH_X86_64;
#else
constexpr uint32_t kArch = AUDIT_ARCH_AARCH64;
#endif

sock_filter stmt(uint16_t code, uint32_t k) { return sock_filter{code, 0, 0, k}; }
sock_filter jump(uint16_t code, uint32_t k, uint8_t jt, uint8_t jf) { return sock_filter{code, jt, jf, k}; }

constexpr uint32_t kSockTypeMask = 0xF;  // strips SOCK_NONBLOCK / SOCK_CLOEXEC

bool set_no_new_privs(Result& r) {
    if (prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) == 0) return true;
    r.unsupported = errno == EINVAL;
    r.detail = std::string("PR_SET_NO_NEW_PRIVS failed: ") + std::strerror(errno);
    return false;
}

}  // namespace

std::vector<sock_filter> build_filter(NetPolicy policy, bool kill_on_violation) {
    const uint32_t deny_perm = kill_on_violation ? SECCOMP_RET_KILL_PROCESS : (SECCOMP_RET_ERRNO | (EPERM & SECCOMP_RET_DATA));
    const uint32_t deny_family =
        kill_on_violation ? SECCOMP_RET_KILL_PROCESS : (SECCOMP_RET_ERRNO | (EAFNOSUPPORT & SECCOMP_RET_DATA));
    const uint32_t allow = SECCOMP_RET_ALLOW;

    std::vector<sock_filter> f;
    f.push_back(stmt(BPF_LD | BPF_W | BPF_ABS, offsetof(seccomp_data, arch)));
    f.push_back(jump(BPF_JMP | BPF_JEQ | BPF_K, kArch, 1, 0));
    f.push_back(stmt(BPF_RET | BPF_K, SECCOMP_RET_KILL_PROCESS));  // foreign ABI (e.g. int 0x80)
    f.push_back(stmt(BPF_LD | BPF_W | BPF_ABS, offsetof(seccomp_data, nr)));
#if defined(__x86_64__)
    f.push_back(jump(BPF_JMP | BPF_JGE | BPF_K, 0x40000000u /* __X32_SYSCALL_BIT */, 0, 1));
    f.push_back(stmt(BPF_RET | BPF_K, deny_perm));
#endif
    for (uint32_t nr : {static_cast<uint32_t>(__NR_io_uring_setup), static_cast<uint32_t>(__NR_io_uring_enter),
                        static_cast<uint32_t>(__NR_io_uring_register)}) {
        f.push_back(jump(BPF_JMP | BPF_JEQ | BPF_K, nr, 0, 1));
        f.push_back(stmt(BPF_RET | BPF_K, deny_perm));
    }
    f.push_back(jump(BPF_JMP | BPF_JEQ | BPF_K, static_cast<uint32_t>(__NR_socket), 1, 0));
    f.push_back(stmt(BPF_RET | BPF_K, allow));
    // socket(domain, type, protocol): low 32 bits of args[0..2] (little-endian).
    f.push_back(stmt(BPF_LD | BPF_W | BPF_ABS, offsetof(seccomp_data, args[0])));
    f.push_back(jump(BPF_JMP | BPF_JEQ | BPF_K, AF_UNIX, 0, 1));
    f.push_back(stmt(BPF_RET | BPF_K, allow));
    if (policy == NetPolicy::UnixAndTcp) {
        // domain is AF_INET or AF_INET6, else deny
        f.push_back(jump(BPF_JMP | BPF_JEQ | BPF_K, AF_INET, 1, 0));
        f.push_back(jump(BPF_JMP | BPF_JEQ | BPF_K, AF_INET6, 0, 7));
        // type & 0xF == SOCK_STREAM, else deny
        f.push_back(stmt(BPF_LD | BPF_W | BPF_ABS, offsetof(seccomp_data, args[1])));
        f.push_back(stmt(BPF_ALU | BPF_AND | BPF_K, kSockTypeMask));
        f.push_back(jump(BPF_JMP | BPF_JEQ | BPF_K, SOCK_STREAM, 0, 4));
        // protocol is 0 or IPPROTO_TCP, else deny (e.g. IPPROTO_SCTP, IPPROTO_MPTCP)
        f.push_back(stmt(BPF_LD | BPF_W | BPF_ABS, offsetof(seccomp_data, args[2])));
        f.push_back(jump(BPF_JMP | BPF_JEQ | BPF_K, 0, 1, 0));
        f.push_back(jump(BPF_JMP | BPF_JEQ | BPF_K, IPPROTO_TCP, 0, 1));
        f.push_back(stmt(BPF_RET | BPF_K, allow));
    }
    f.push_back(stmt(BPF_RET | BPF_K, deny_family));
    return f;
}

Result install_network_filter(NetPolicy policy, bool kill_on_violation) {
    std::vector<sock_filter> f = build_filter(policy, kill_on_violation);
    Result r;
    if (!set_no_new_privs(r)) return r;
    sock_fprog prog{static_cast<unsigned short>(f.size()), f.data()};
    if (syscall(SYS_seccomp, SECCOMP_SET_MODE_FILTER, SECCOMP_FILTER_FLAG_TSYNC, &prog) != 0) {
        const int err = errno;
        r.unsupported = err == ENOSYS || err == EINVAL;
        r.detail = std::string("seccomp(SECCOMP_SET_MODE_FILTER) failed: ") + std::strerror(err);
        return r;
    }
    r.installed = true;
    r.detail = std::string(policy == NetPolicy::UnixOnly ? "network filter (unix sockets only)" : "network filter (unix + TCP)") +
               (kill_on_violation ? " installed, kill on violation" : " installed");
    return r;
}

static_assert(sizeof(sock_filter) == sizeof(uint64_t), "sock_filter is 8 bytes");

ChildFilter::ChildFilter(NetPolicy policy, bool kill_on_violation) {
    const auto f = build_filter(policy, kill_on_violation);
    program_.resize(f.size());
    std::memcpy(program_.data(), f.data(), f.size() * sizeof(sock_filter));
}

bool ChildFilter::apply() const noexcept {
    if (program_.empty()) return false;
    if (prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0) return false;
    sock_fprog prog{static_cast<unsigned short>(program_.size()),
                    reinterpret_cast<sock_filter*>(const_cast<uint64_t*>(program_.data()))};
    return syscall(SYS_seccomp, SECCOMP_SET_MODE_FILTER, 0, &prog) == 0;
}

int landlock_abi() {
#if defined(SYS_landlock_create_ruleset)
    const long v = syscall(SYS_landlock_create_ruleset, nullptr, 0, LANDLOCK_CREATE_RULESET_VERSION);
    return v > 0 ? static_cast<int>(v) : 0;
#else
    return 0;
#endif
}

Result restrict_tcp_ports(const std::vector<uint16_t>& connect_ports, const std::vector<uint16_t>& bind_ports) {
    Result r;
#if defined(SYS_landlock_create_ruleset) && defined(LANDLOCK_ACCESS_NET_CONNECT_TCP)
    const int abi = landlock_abi();
    if (abi < 4) {
        r.unsupported = true;
        r.detail = abi == 0 ? "Landlock is not enabled in this kernel" : "Landlock ABI " + std::to_string(abi) + " has no network rules (needs 4)";
        return r;
    }
    struct {
        uint64_t handled_access_fs;
        uint64_t handled_access_net;
    } attr{0, LANDLOCK_ACCESS_NET_BIND_TCP | LANDLOCK_ACCESS_NET_CONNECT_TCP};
    const long fd = syscall(SYS_landlock_create_ruleset, &attr, sizeof attr, 0);
    if (fd < 0) {
        r.detail = std::string("landlock_create_ruleset failed: ") + std::strerror(errno);
        return r;
    }
    auto add = [&](uint16_t port, uint64_t access) {
        landlock_net_port_attr rule{access, port};
        return syscall(SYS_landlock_add_rule, fd, LANDLOCK_RULE_NET_PORT, &rule, 0) == 0;
    };
    bool ok = true;
    for (auto p : connect_ports) ok = ok && add(p, LANDLOCK_ACCESS_NET_CONNECT_TCP);
    for (auto p : bind_ports) ok = ok && add(p, LANDLOCK_ACCESS_NET_BIND_TCP);
    if (!ok) {
        r.detail = std::string("landlock_add_rule failed: ") + std::strerror(errno);
        close(static_cast<int>(fd));
        return r;
    }
    if (!set_no_new_privs(r)) {
        close(static_cast<int>(fd));
        return r;
    }
    if (syscall(SYS_landlock_restrict_self, fd, 0) != 0) {
        r.detail = std::string("landlock_restrict_self failed: ") + std::strerror(errno);
        close(static_cast<int>(fd));
        return r;
    }
    close(static_cast<int>(fd));
    r.installed = true;
    std::string ports;
    for (auto p : connect_ports) ports += (ports.empty() ? "" : ",") + std::to_string(p);
    r.detail = "Landlock: TCP connect only to port(s) " + (ports.empty() ? std::string("none") : ports);
#else
    (void)connect_ports;
    (void)bind_ports;
    r.unsupported = true;
    r.detail = "built without Landlock headers";
#endif
    return r;
}

#else

Result install_network_filter(NetPolicy, bool) {
    Result r;
    r.unsupported = true;
    r.detail = "seccomp filters are only implemented for Linux on x86_64 and aarch64";
    return r;
}

int landlock_abi() { return 0; }

ChildFilter::ChildFilter(NetPolicy, bool) {}
bool ChildFilter::apply() const noexcept { return false; }

Result restrict_tcp_ports(const std::vector<uint16_t>&, const std::vector<uint16_t>&) {
    Result r;
    r.unsupported = true;
    r.detail = "Landlock is Linux-only";
    return r;
}

#endif

}  // namespace opca::sandbox
