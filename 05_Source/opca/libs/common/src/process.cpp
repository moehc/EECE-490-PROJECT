#include "opca/common/process.hpp"

#include "opca/common/sandbox.hpp"

#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <cstring>
#include <stdexcept>
#include <tuple>

namespace opca::proc {

namespace {

void close_fd(int& fd) {
    if (fd >= 0) ::close(fd);
    fd = -1;
}

// Exit codes the child uses to report a failure before exec.
constexpr int kExecFailed = 126;
constexpr int kSetupFailed = 125;

}  // namespace

Result run(const std::vector<std::string>& argv, const Options& opt) {
    if (argv.empty()) throw std::invalid_argument("proc::run: empty argv");
    // Everything the child needs is prepared here: after fork() it may not allocate.
    std::vector<char*> args;
    for (const auto& a : argv) args.push_back(const_cast<char*>(a.c_str()));
    args.push_back(nullptr);
    std::vector<std::string> env_s = opt.env.empty() ? std::vector<std::string>{"PATH=/usr/bin:/bin", "HOME=/nonexistent", "LC_ALL=C"}
                                                     : opt.env;
    std::vector<char*> env;
    for (auto& e : env_s) env.push_back(e.data());
    env.push_back(nullptr);
    const sandbox::ChildFilter filter(sandbox::NetPolicy::UnixOnly, false);
    const bool want_filter = opt.no_network && filter.supported();

    int in_pipe[2], out_pipe[2], err_pipe[2], status_pipe[2];
    if (::pipe2(in_pipe, O_CLOEXEC) || ::pipe2(out_pipe, O_CLOEXEC) || ::pipe2(err_pipe, O_CLOEXEC) || ::pipe2(status_pipe, O_CLOEXEC)) {
        throw std::runtime_error(std::string("pipe failed: ") + std::strerror(errno));
    }
    const auto t0 = std::chrono::steady_clock::now();
    const pid_t pid = ::fork();
    if (pid < 0) throw std::runtime_error(std::string("fork failed: ") + std::strerror(errno));
    if (pid == 0) {
        // Child: async-signal-safe calls only.
        ::setpgid(0, 0);
        ::dup2(in_pipe[0], 0);
        ::dup2(out_pipe[1], 1);
        ::dup2(err_pipe[1], 2);
        if (!opt.cwd.empty() && ::chdir(opt.cwd.c_str()) != 0) ::_exit(kSetupFailed);
        auto limit = [](int res, rlim_t v) {
            if (v == 0) return true;
            rlimit rl{v, v};
            return ::setrlimit(res, &rl) == 0;
        };
        if (!limit(RLIMIT_CPU, static_cast<rlim_t>(opt.cpu_seconds)) || !limit(RLIMIT_AS, static_cast<rlim_t>(opt.memory_bytes)) ||
            !limit(RLIMIT_FSIZE, static_cast<rlim_t>(opt.file_bytes))) {
            ::_exit(kSetupFailed);
        }
        rlimit core{0, 0};
        ::setrlimit(RLIMIT_CORE, &core);
        char ok = '0';
        if (want_filter) {
            if (!filter.apply()) ::_exit(kSetupFailed);
            ok = '1';
        }
        (void)!::write(status_pipe[1], &ok, 1);
        // Descriptors other than 0-2 are close-on-exec (pipe2) or closed here.
#if defined(SYS_close_range)
        ::syscall(SYS_close_range, 3u, ~0u, 4u /* CLOSE_RANGE_CLOEXEC */);
#endif
        ::execve(args[0], args.data(), env.data());
        ::_exit(kExecFailed);
    }
    ::setpgid(pid, pid);
    ::close(in_pipe[0]);
    ::close(out_pipe[1]);
    ::close(err_pipe[1]);
    ::close(status_pipe[1]);
    int in_fd = in_pipe[1], out_fd = out_pipe[0], err_fd = err_pipe[0];
    ::fcntl(in_fd, F_SETFL, O_NONBLOCK);
    if (opt.input.empty()) close_fd(in_fd);

    Result r;
    char ok = 0;
    if (::read(status_pipe[0], &ok, 1) == 1) r.sandboxed = ok == '1';
    ::close(status_pipe[0]);

    size_t written = 0;
    char buf[65536];
    const auto deadline = t0 + std::chrono::milliseconds(opt.timeout_ms);
    while (out_fd >= 0 || err_fd >= 0) {
        const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - std::chrono::steady_clock::now()).count();
        if (left <= 0) {
            r.timed_out = true;
            ::kill(-pid, SIGKILL);
            break;
        }
        pollfd fds[3];
        int n = 0, i_out = -1, i_err = -1, i_in = -1;
        if (out_fd >= 0) { fds[n] = {out_fd, POLLIN, 0}; i_out = n++; }
        if (err_fd >= 0) { fds[n] = {err_fd, POLLIN, 0}; i_err = n++; }
        if (in_fd >= 0) { fds[n] = {in_fd, POLLOUT, 0}; i_in = n++; }
        const int pr = ::poll(fds, static_cast<nfds_t>(n), static_cast<int>(std::min<long long>(left, 1000)));
        if (pr < 0 && errno != EINTR) break;
        if (pr <= 0) continue;
        if (i_in >= 0 && (fds[i_in].revents & (POLLOUT | POLLERR | POLLHUP))) {
            const ssize_t w = ::write(in_fd, opt.input.data() + written, opt.input.size() - written);
            if (w > 0) written += static_cast<size_t>(w);
            if ((w < 0 && errno != EAGAIN) || written >= opt.input.size()) close_fd(in_fd);
        }
        for (auto [idx, fd, dst] : {std::tuple{i_out, &out_fd, &r.out}, std::tuple{i_err, &err_fd, &r.err}}) {
            if (idx < 0 || !(fds[idx].revents & (POLLIN | POLLHUP | POLLERR))) continue;
            const ssize_t got = ::read(*fd, buf, sizeof buf);
            if (got <= 0) {
                close_fd(*fd);
                continue;
            }
            if (dst->size() + static_cast<size_t>(got) > opt.max_output) {
                r.output_truncated = true;
                dst->append(buf, opt.max_output - std::min(opt.max_output, dst->size()));
            } else {
                dst->append(buf, static_cast<size_t>(got));
            }
        }
    }
    close_fd(in_fd);
    close_fd(out_fd);
    close_fd(err_fd);
    int status = 0;
    while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {
    }
    ::kill(-pid, SIGKILL);  // anything the program left behind in its group
    r.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (WIFEXITED(status)) {
        r.exit_code = WEXITSTATUS(status);
        if (r.exit_code == kExecFailed && r.out.empty() && r.err.empty()) {
            throw std::runtime_error("cannot run " + argv[0]);
        }
    } else if (WIFSIGNALED(status)) {
        r.signal = WTERMSIG(status);
    }
    return r;
}

}  // namespace opca::proc
