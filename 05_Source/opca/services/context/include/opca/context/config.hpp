#pragma once
// opca-contextd configuration (TOML). See config/context.example.toml for every key with comments.

#include "opca/common/sandbox.hpp"

#include <cstddef>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace opca::context {

struct ConfigError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct RepoConfig {
    std::string name;   // shown to the model as the path prefix of retrieved snippets
    std::string path;   // git: a bare mirror or a clone (read-only is fine); dir: a directory tree
    std::string kind = "git";
    std::string ref = "HEAD";  // git: the ref to index (refs/heads/main, a tag, HEAD)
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
        int port = 8085;
        int threads = 16;
        size_t max_body_bytes = 4u << 20;
        std::string api_key_file;  // callers: the gateway (forward-scope key) and admins
        Tls tls;
    } server;

    struct Index {
        std::string dir = "/var/lib/opca/index";
        int refresh_interval_s = 30;
        size_t max_file_bytes = 1u << 20;
        std::vector<std::string> extensions;  // empty = the defaults (C/C++, Python, JS/TS, Go, Java, Rust, ...)
        std::vector<std::string> exclude_dirs;  // directory names skipped anywhere in the tree
        double compact_deleted_ratio = 0.25;    // rebuild the vector index when this share is deleted
    } index;

    struct Chunking {
        int max_chunk_tokens = 384;
        int min_chunk_tokens = 12;
        int window_lines = 60;   // fallback chunker for files without a grammar
        int overlap_lines = 8;
    } chunking;

    struct Embeddings {
        std::string kind = "service";  // service: opca-inferd /v1/embeddings; lexical: hashed bag of words (CPU fallback)
        std::string url = "http://127.0.0.1:8081";
        std::string api_key_file;
        std::string ca_file;
        std::string model;  // model id sent in the request ("" = the service's embedding model)
        int batch = 16;
        int timeout_ms = 30000;
        int query_timeout_ms = 2000;
        int lexical_dims = 1024;
        // Qwen3-Embedding expects an instruction on queries (not on documents).
        std::string query_instruction = "Instruct: Given a piece of code, retrieve code from the repository that it uses or that is similar\nQuery: ";
    } embeddings;

    struct Tokenizer {
        std::string model_path;  // GGUF whose vocabulary counts tokens (the completion model); "" = estimate
    } tokenizer;

    struct Retrieval {
        int top_k = 8;
        int candidates = 64;
        double min_score = 0.25;
        int query_prefix_lines = 40;  // FIM query: the last lines before the cursor ...
        int query_suffix_lines = 8;   // ... and the first lines after it
        int workers = 2;              // background query refreshes
        int cache_users = 256;
    } retrieval;

    struct Budgets {
        int fim_tokens = 1024;              // retrieved snippets in an inline-completion prompt
        int fim_total_extra_tokens = 2048;  // = opca-inferd fim.max_extra_tokens (IDE chunks + retrieved)
        int chat_tokens = 3072;
    } budgets;

    std::vector<RepoConfig> repos;
    std::map<std::string, std::vector<std::string>> access;  // user -> repos; users not listed see all repos
    bool access_default_all = true;                          // false: unlisted users see none

    sandbox::Mode sandbox = sandbox::Mode::Required;
    std::string log_level = "info";
    bool log_json = false;

    // Repos `user` may retrieve from.
    std::vector<std::string> repos_for(const std::string& user) const;
};

Config parse_config(const std::string& toml_text, const std::string& base_dir = {});
Config load_config(const std::string& path);

const std::vector<std::string>& default_extensions();
const std::vector<std::string>& default_exclude_dirs();

}  // namespace opca::context
