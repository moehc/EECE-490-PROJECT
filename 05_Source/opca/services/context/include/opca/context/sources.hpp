#pragma once
// Reading repositories without network access.
//
// git: the plumbing commands rev-parse, ls-tree and cat-file --batch on a mirror or clone, run as a
// child process with a clean environment and -c protocol.allow=never (no transport can be used),
// no system/global config, no hooks involved, safe.directory=* (mirrors are owned by the host's
// sync user and mounted read-only). Blob ids come from git, so a changed file is a changed id.
// dir: a plain directory tree; a file's id is its size, modification time and SHA-256.

#include <cstdint>
#include <string>
#include <vector>

namespace opca::context {

struct SourceFile {
    std::string path;  // relative, '/' separated
    std::string id;    // blob id (git) or content signature (dir)
    uint64_t size = 0;
};

class Source {
public:
    virtual ~Source() = default;
    // Current revision ("" if unavailable); for dir sources a digest of the listing.
    virtual std::string revision() = 0;
    virtual std::vector<SourceFile> list(const std::string& revision) = 0;
    // Contents for files from list(); same order. Throws on failure.
    virtual std::vector<std::string> read(const std::vector<SourceFile>& files) = 0;
};

class GitSource final : public Source {
public:
    GitSource(std::string repo_path, std::string ref, std::string git_binary = "git");
    std::string revision() override;
    std::vector<SourceFile> list(const std::string& revision) override;
    std::vector<std::string> read(const std::vector<SourceFile>& files) override;

private:
    std::vector<std::string> base_args() const;
    std::string path_;
    std::string ref_;
    std::string git_;
};

class DirSource final : public Source {
public:
    explicit DirSource(std::string root, std::vector<std::string> exclude_dirs);
    std::string revision() override;
    std::vector<SourceFile> list(const std::string& revision) override;
    std::vector<std::string> read(const std::vector<SourceFile>& files) override;

private:
    std::string root_;
    std::vector<std::string> exclude_;
};

// Runs a program (no shell) with a minimal environment; returns stdout. `input` is written to
// stdin. Throws std::runtime_error with stderr's first line when the exit status is not 0.
std::string run_program(const std::vector<std::string>& argv, const std::string& input = {}, size_t max_output = 512u << 20);

// Absolute path of `name` on PATH (or `name` itself if it contains '/'); "" if not found.
std::string find_program(const std::string& name);

}  // namespace opca::context
