#pragma once
// opca-inferd configuration (TOML). See config/inferd.example.toml for every key with comments.

#include "opca/common/sandbox.hpp"
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace opca::inferd {

struct ConfigError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// off: no filter. best_effort: install it, log a warning if the kernel refuses. required: refuse to
// start without it. strict: like required, and a violation kills the process instead of failing
// the call (used by the zero-egress test; also suits deployments that prefer a crash to a retry).
using SeccompMode = sandbox::Mode;

struct LoraConfig {
    std::string path;
    float scale = 1.0f;
    std::string sha256;  // empty: not verified (logged as a warning)
};

struct ModelConfig {
    std::string id;
    std::vector<std::string> roles;  // any of: fim, completion, chat, review, embed
    std::string path;
    std::string sha256;              // empty: not verified (logged as a warning)
    bool embedding = false;
    std::string pooling = "last";    // embedding models: last | mean | cls
    int n_gpu_layers = -1;           // -1: all layers on the GPU (ignored on CPU-only builds)
    int slots = 4;                   // parallel sequences, each with its own KV cache
    int ctx_per_slot = 4096;         // tokens of context per slot
    int n_batch = 2048;              // logical batch (tokens per llama_process call)
    int n_ubatch = 512;              // physical batch
    std::string kv_type = "q8_0";    // f16 | q8_0 | q4_0
    std::string flash_attn = "auto"; // auto | on | off
    int threads = 0;                 // CPU threads; 0 = all hardware threads
    int max_input_tokens = 2048;     // embedding models: longest single input
    std::string chat_template;       // optional override of the template stored in the GGUF
    std::vector<LoraConfig> lora;
};

struct TlsConfig {
    bool enabled = false;
    std::string cert_file;
    std::string key_file;
    std::string client_ca_file;  // non-empty: clients must present a certificate signed by this CA (mTLS)
};

struct ServerConfig {
    std::string host = "127.0.0.1";
    int port = 8081;
    int threads = 64;  // a keep-alive connection holds a worker while open
    size_t max_body_bytes = 4u * 1024u * 1024u;
    int request_timeout_s = 300;
    std::string api_key_file;  // optional: one bearer key per line, '#' comments
    TlsConfig tls;
};

struct EngineConfig {
    int idle_wait_ms = 50;
    int interactive_window_ms = 1500;       // completion traffic this recent keeps chat in "yield" mode
    int prefill_chunk_ms_interactive = 15;  // chat/review prefill chunk size while completions are active
    int max_prefill_chunk_ms = 100;         // chat/review prefill chunk otherwise (0 = whole batches)
    int chat_max_stall_ms = 100;            // chat decode never waits longer than this behind completions
    int cache_reuse_min_chunk = 64;         // KV shifting reuse; 0 disables
    int max_queue = 256;
};

struct FimConfig {
    int max_prefix_tokens = 1024;
    int max_suffix_tokens = 256;
    int max_extra_tokens = 2048;
    int cold_prefill_budget_ms = 110;       // a cold slot gets only the prompt this many ms of prefill covers
    int cold_prompt_tokens_default = 1024;  // used until the prefill rate has been measured
    int default_n_predict = 64;
    int max_n_predict = 256;
    std::string repo_name = "repo";
};

struct ChatConfig {
    int default_n_predict = 512;
    int max_n_predict = 4096;
};

struct Config {
    ServerConfig server;
    EngineConfig engine;
    FimConfig fim;
    ChatConfig chat;
    SeccompMode seccomp = SeccompMode::Required;  // fail closed
    std::string log_level = "info";
    bool log_json = false;
    std::vector<ModelConfig> models;

    const ModelConfig* model_for_role(const std::string& role) const;
    const ModelConfig* model_by_id(const std::string& id) const;
};

// Parses TOML text; relative paths resolve against base_dir. Throws ConfigError naming the key.
Config parse_config(const std::string& toml_text, const std::string& base_dir = "");
// Reads and parses a file; relative paths resolve against the file's directory.
Config load_config(const std::string& path);

}  // namespace opca::inferd
