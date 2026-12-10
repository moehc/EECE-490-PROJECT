#pragma once
// opca-reviewd configuration (TOML). See config/review.example.toml.

#include "opca/common/sandbox.hpp"

#include <cstddef>
#include <stdexcept>
#include <string>

namespace opca::review {

struct ConfigError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct Config {
    struct Tls {
        bool enabled = false;
        std::string cert_file;
        std::string key_file;
        std::string client_ca_file;
    };
    struct Server {
        std::string host = "127.0.0.1";
        int port = 8090;
        int threads = 16;
        size_t max_body_bytes = 8u << 20;
        std::string api_key_file;
        Tls tls;
    } server;

    struct Review {
        std::string work_dir = "/tmp/opca-review";  // tmpfs in the container; one directory per job, removed after
        size_t sync_max_bytes = 256u << 10;           // larger requests become jobs (202 + GET /v1/review/jobs/<id>)
        int max_files = 500;
        size_t max_file_bytes = 1u << 20;
        int max_jobs = 4;                             // reviews running at once; more wait
        int job_ttl_s = 3600;                         // finished job results are kept this long
        int max_findings = 200;
    } review;

    struct Analyzers {
        bool builtin = true;  // tree-sitter rules (SQL injection, buffer overflow, path traversal, ...)
        bool secrets = true;  // the secret scanner
        std::string clang_tidy = "/usr/bin/clang-tidy";  // "" disables
        std::string clang_tidy_checks =
            "-*,clang-analyzer-security.*,clang-analyzer-core.*,clang-analyzer-unix.*,clang-analyzer-cplusplus.*,"
            "bugprone-*,cert-*,-bugprone-easily-swappable-parameters,-cert-err58-cpp";
        std::string cppcheck = "/usr/bin/cppcheck";      // "" disables
        std::string semgrep;                             // off by default (Python): path to semgrep
        std::string semgrep_rules;                       // local rules directory (never the registry)
        std::string git = "/usr/bin/git";                // for checking model patches (git apply --check)
        int timeout_s = 120;
        int cpu_s = 300;
        size_t memory_mb = 4096;
        std::string cxx_std = "c++17";
    } analyzers;

    struct Llm {
        std::string url;  // opca-inferd; "" disables triage
        std::string api_key_file;
        std::string ca_file;
        int max_findings = 20;     // triaged per review, most severe first
        int context_lines = 12;    // code shown around a finding
        int max_tokens = 600;
        int timeout_s = 180;
        int parallel = 2;
    } llm;

    sandbox::Mode sandbox = sandbox::Mode::Required;
    std::string log_level = "info";
    bool log_json = false;
};

Config parse_config(const std::string& toml_text, const std::string& base_dir = {});
Config load_config(const std::string& path);

}  // namespace opca::review
