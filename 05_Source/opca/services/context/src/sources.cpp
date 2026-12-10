#include "opca/context/sources.hpp"

#include "opca/common/sha256.hpp"

#include <fcntl.h>
#include <poll.h>
#include <spawn.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <csignal>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>

extern char** environ;

namespace opca::context {

namespace {

namespace fs = std::filesystem;

void close_fd(int& fd) {
    if (fd >= 0) ::close(fd);
    fd = -1;
}

}  // namespace

std::string find_program(const std::string& name) {
    if (name.find('/') != std::string::npos) return ::access(name.c_str(), X_OK) == 0 ? name : std::string();
    for (const char* dir : {"/usr/bin", "/bin", "/usr/local/bin"}) {
        const std::string p = std::string(dir) + "/" + name;
        if (::access(p.c_str(), X_OK) == 0) return p;
    }
    return {};
}

std::string run_program(const std::vector<std::string>& argv, const std::string& input, size_t max_output) {
    if (argv.empty()) throw std::invalid_argument("run_program: empty argv");
    int in_pipe[2], out_pipe[2], err_pipe[2];
    if (::pipe2(in_pipe, O_CLOEXEC) != 0 || ::pipe2(out_pipe, O_CLOEXEC) != 0 || ::pipe2(err_pipe, O_CLOEXEC) != 0) {
        throw std::runtime_error(std::string("pipe failed: ") + std::strerror(errno));
    }
    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    posix_spawn_file_actions_adddup2(&fa, in_pipe[0], 0);
    posix_spawn_file_actions_adddup2(&fa, out_pipe[1], 1);
    posix_spawn_file_actions_adddup2(&fa, err_pipe[1], 2);

    std::vector<char*> args;
    for (const auto& a : argv) args.push_back(const_cast<char*>(a.c_str()));
    args.push_back(nullptr);
    // A minimal environment: nothing from the service's environment reaches git.
    std::vector<std::string> env_s = {"PATH=/usr/bin:/bin", "HOME=/nonexistent", "LC_ALL=C", "GIT_CONFIG_NOSYSTEM=1",
                                      "GIT_CONFIG_GLOBAL=/dev/null", "GIT_TERMINAL_PROMPT=0", "GIT_NO_REPLACE_OBJECTS=1",
                                      "GIT_OPTIONAL_LOCKS=0"};
    std::vector<char*> env;
    for (auto& e : env_s) env.push_back(e.data());
    env.push_back(nullptr);

    pid_t pid = -1;
    const int rc = ::posix_spawn(&pid, argv[0].c_str(), &fa, nullptr, args.data(), env.data());
    posix_spawn_file_actions_destroy(&fa);
    ::close(in_pipe[0]);
    ::close(out_pipe[1]);
    ::close(err_pipe[1]);
    int in_fd = in_pipe[1], out_fd = out_pipe[0], err_fd = err_pipe[0];
    if (rc != 0) {
        close_fd(in_fd);
        close_fd(out_fd);
        close_fd(err_fd);
        throw std::runtime_error("cannot run " + argv[0] + ": " + std::strerror(rc));
    }
    ::fcntl(in_fd, F_SETFL, O_NONBLOCK);

    std::string out, err;
    size_t written = 0;
    if (input.empty()) close_fd(in_fd);
    bool overflow = false;
    char buf[65536];
    while (out_fd >= 0 || err_fd >= 0) {
        pollfd fds[3];
        int n = 0;
        int i_out = -1, i_err = -1, i_in = -1;
        if (out_fd >= 0) { fds[n] = {out_fd, POLLIN, 0}; i_out = n++; }
        if (err_fd >= 0) { fds[n] = {err_fd, POLLIN, 0}; i_err = n++; }
        if (in_fd >= 0) { fds[n] = {in_fd, POLLOUT, 0}; i_in = n++; }
        if (::poll(fds, static_cast<nfds_t>(n), 60000) <= 0) {
            if (errno == EINTR) continue;
            ::kill(pid, SIGKILL);
            break;
        }
        if (i_in >= 0 && (fds[i_in].revents & (POLLOUT | POLLERR | POLLHUP))) {
            const ssize_t w = ::write(in_fd, input.data() + written, input.size() - written);
            if (w > 0) written += static_cast<size_t>(w);
            if (w < 0 && errno != EAGAIN) written = input.size();
            if (written >= input.size()) close_fd(in_fd);
        }
        if (i_out >= 0 && (fds[i_out].revents & (POLLIN | POLLHUP | POLLERR))) {
            const ssize_t r = ::read(out_fd, buf, sizeof buf);
            if (r <= 0) close_fd(out_fd);
            else if (out.size() + static_cast<size_t>(r) > max_output) {
                overflow = true;
                ::kill(pid, SIGKILL);
                close_fd(out_fd);
            } else {
                out.append(buf, static_cast<size_t>(r));
            }
        }
        if (i_err >= 0 && (fds[i_err].revents & (POLLIN | POLLHUP | POLLERR))) {
            const ssize_t r = ::read(err_fd, buf, sizeof buf);
            if (r <= 0) close_fd(err_fd);
            else if (err.size() < 4096) err.append(buf, static_cast<size_t>(r));
        }
    }
    close_fd(in_fd);
    close_fd(out_fd);
    close_fd(err_fd);
    int status = 0;
    while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {
    }
    if (overflow) throw std::runtime_error(argv[0] + ": output too large");
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        const auto nl = err.find('\n');
        throw std::runtime_error(argv[0] + " " + (argv.size() > 1 ? argv.back() : std::string()) + " failed: " +
                                 (err.empty() ? std::string("exit status ") + std::to_string(WEXITSTATUS(status)) : err.substr(0, nl)));
    }
    return out;
}

// ---- git ----

GitSource::GitSource(std::string repo_path, std::string ref, std::string git_binary)
    : path_(std::move(repo_path)), ref_(std::move(ref)), git_(find_program(git_binary)) {
    if (git_.empty()) throw std::runtime_error("git is not installed (needed for kind = \"git\" repos)");
}

std::vector<std::string> GitSource::base_args() const {
    return {git_, "-c", "protocol.allow=never", "-c", "core.fsmonitor=false", "-c", "safe.directory=*", "-c",
            "core.hooksPath=/dev/null", "-C", path_};
}

std::string GitSource::revision() {
    auto args = base_args();
    for (const char* a : {"rev-parse", "--verify", "--quiet"}) args.emplace_back(a);
    args.push_back(ref_ + "^{commit}");
    std::string out;
    try {
        out = run_program(args);
    } catch (const std::exception&) {
        return {};
    }
    while (!out.empty() && (out.back() == '\n' || out.back() == '\r')) out.pop_back();
    return out;
}

std::vector<SourceFile> GitSource::list(const std::string& revision) {
    auto args = base_args();
    for (const char* a : {"ls-tree", "-r", "-l", "-z", "--full-tree"}) args.emplace_back(a);
    args.push_back(revision);
    const std::string out = run_program(args);
    std::vector<SourceFile> files;
    size_t pos = 0;
    while (pos < out.size()) {
        const size_t end = out.find('\0', pos);
        const std::string_view rec(out.data() + pos, (end == std::string::npos ? out.size() : end) - pos);
        pos = end == std::string::npos ? out.size() : end + 1;
        // "<mode> SP <type> SP <object> SP+ <size> TAB <path>"
        const size_t tab = rec.find('\t');
        if (tab == std::string_view::npos) continue;
        std::istringstream meta{std::string(rec.substr(0, tab))};
        std::string mode, type, object, size;
        meta >> mode >> type >> object >> size;
        if (type != "blob" || mode == "120000" || mode == "160000") continue;  // no symlinks, no submodules
        SourceFile f;
        f.path = std::string(rec.substr(tab + 1));
        f.id = object;
        f.size = size == "-" ? 0 : std::stoull(size);
        files.push_back(std::move(f));
    }
    return files;
}

std::vector<std::string> GitSource::read(const std::vector<SourceFile>& files) {
    std::vector<std::string> out;
    if (files.empty()) return out;
    std::string input;
    for (const auto& f : files) input += f.id + "\n";
    auto args = base_args();
    args.emplace_back("cat-file");
    args.emplace_back("--batch");
    const std::string raw = run_program(args, input);
    // "<oid> SP <type> SP <size> LF <contents> LF" per object
    size_t pos = 0;
    for (size_t i = 0; i < files.size(); ++i) {
        const size_t nl = raw.find('\n', pos);
        if (nl == std::string::npos) throw std::runtime_error("git cat-file: truncated output");
        const std::string header = raw.substr(pos, nl - pos);
        if (header.size() > 8 && header.compare(header.size() - 8, 8, " missing") == 0) {
            throw std::runtime_error("git cat-file: object missing: " + files[i].id);
        }
        const size_t sp = header.rfind(' ');
        const size_t size = std::stoull(header.substr(sp + 1));
        if (nl + 1 + size > raw.size()) throw std::runtime_error("git cat-file: truncated object");
        out.emplace_back(raw.substr(nl + 1, size));
        pos = nl + 1 + size + 1;
    }
    return out;
}

// ---- plain directories ----

DirSource::DirSource(std::string root, std::vector<std::string> exclude_dirs)
    : root_(std::move(root)), exclude_(std::move(exclude_dirs)) {}

std::vector<SourceFile> DirSource::list(const std::string&) {
    std::vector<SourceFile> files;
    std::error_code ec;
    fs::recursive_directory_iterator it(root_, fs::directory_options::skip_permission_denied, ec), end;
    if (ec) throw std::runtime_error("cannot read " + root_ + ": " + ec.message());
    for (; it != end; it.increment(ec)) {
        if (ec) break;
        const auto& e = *it;
        const std::string name = e.path().filename().string();
        if (e.is_directory(ec) && !e.is_symlink(ec)) {
            if (std::find(exclude_.begin(), exclude_.end(), name) != exclude_.end() || name == ".git") it.disable_recursion_pending();
            continue;
        }
        if (!e.is_regular_file(ec) || e.is_symlink(ec)) continue;  // symlinks could point outside the tree
        struct stat st{};
        if (::stat(e.path().c_str(), &st) != 0) continue;
        SourceFile f;
        f.path = fs::relative(e.path(), root_, ec).generic_string();
        f.size = static_cast<uint64_t>(st.st_size);
        f.id = std::to_string(st.st_size) + ":" + std::to_string(st.st_mtim.tv_sec) + "." + std::to_string(st.st_mtim.tv_nsec);
        files.push_back(std::move(f));
    }
    std::sort(files.begin(), files.end(), [](const auto& a, const auto& b) { return a.path < b.path; });
    return files;
}

std::string DirSource::revision() {
    std::string listing;
    for (const auto& f : list({})) listing += f.path + "\t" + f.id + "\n";
    return sha256_hex(listing);
}

std::vector<std::string> DirSource::read(const std::vector<SourceFile>& files) {
    std::vector<std::string> out;
    for (const auto& f : files) {
        std::ifstream in(fs::path(root_) / f.path, std::ios::binary);
        if (!in) throw std::runtime_error("cannot read " + f.path);
        std::stringstream ss;
        ss << in.rdbuf();
        out.push_back(ss.str());
    }
    return out;
}

}  // namespace opca::context
