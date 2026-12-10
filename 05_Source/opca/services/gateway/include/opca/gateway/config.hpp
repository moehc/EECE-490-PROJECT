#pragma once
// opca-gatewayd configuration (TOML). See config/gateway.example.toml for every key with comments.

#include "opca/common/sandbox.hpp"

#include <cstddef>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace opca::gateway {

struct ConfigError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// How a developer proves who they are.
//   key           Authorization: Bearer <key>; user = the key's name in auth.key_file
//   cert          TLS client certificate issued by server.tls.client_ca_file; user = certificate CN
//   key_or_cert   either one (a key wins when both are presented)
//   key_and_cert  both, and the certificate CN must equal the key's name (a leaked key alone is useless)
enum class AuthMode { Key, Cert, KeyOrCert, KeyAndCert };

// Request roles the gateway routes on.
enum class Role { Completion, Chat, Embed, Review, Context };
const char* role_name(Role role);
bool parse_role(const std::string& text, Role& out);

struct Limits {
    int requests_per_minute = 600;            // token bucket, burst = one minute's worth
    int completion_tokens_per_minute = 40000;  // generated tokens; 0 = unlimited
    int prompt_tokens_per_minute = 0;          // prompt tokens (incl. cached); 0 = unlimited
    int max_concurrent = 8;                    // requests in flight per user (streams included)
    int max_tokens_per_request = 2048;         // max_tokens / n_predict above this are clamped
};

struct BackendConfig {
    std::string name;
    std::string url;  // http://host:port or https://host:port, no path
    std::vector<Role> roles;
    int tier = 0;                    // 0 = primary; higher tiers are used only when lower ones fail
    std::string api_key_file;        // file with the raw key (a forward-scope key in inferd's key file)
    std::string ca_file;             // https: CA that signed the backend's certificate
    std::string client_cert_file;    // https: client certificate when the backend requires mTLS
    std::string client_key_file;
    int connect_timeout_ms = 1000;

    // Derived from url.
    std::string scheme;
    std::string host;
    int port = 0;
};

struct Config {
    struct Tls {
        bool enabled = true;
        std::string cert_file;
        std::string key_file;
        std::string client_ca_file;  // required for auth modes that use certificates
    };
    struct Server {
        std::string host = "0.0.0.0";
        int port = 8443;
        int threads = 64;
        size_t max_body_bytes = 2u << 20;
        int request_timeout_s = 300;
        bool allow_plaintext = false;  // only honoured on a loopback address (tests, local debugging)
        Tls tls;
    } server;

    struct Auth {
        AuthMode mode = AuthMode::Key;
        std::string key_file;
    } auth;

    Limits limits;
    std::map<std::string, Limits> user_limits;  // [limits.users.<name>] overrides

    struct Audit {
        std::string path = "/var/log/opca/audit.jsonl";
        size_t max_bytes = 100u << 20;  // rotate to <path>.<last seq> beyond this size
        bool fsync = false;             // fsync after every record (durable, slower)
    } audit;

    struct Health {
        int interval_ms = 2000;
        int timeout_ms = 1000;
        int failure_threshold = 3;  // consecutive failed checks or read errors before a backend is marked down
    } health;

    struct RetryAfter {
        int completion_s = 1;  // inline completions are worthless later; tell the IDE to retry soon
        int chat_s = 10;
    } retry_after;

    // Repository context from opca-contextd (backends with role "context"). Inline completion waits
    // at most completion_timeout_ms (the context engine answers from its cache), then goes on without.
    struct Context {
        int completion_timeout_ms = 50;
        int chat_timeout_ms = 5000;
    } context;

    struct Metrics {
        std::string host = "127.0.0.1";  // separate plain-HTTP listener for Prometheus; never exposed to IDEs
        int port = 0;                    // 0 = disabled
    } metrics;

    std::vector<BackendConfig> backends;
    sandbox::Mode sandbox = sandbox::Mode::Required;
    std::string log_level = "info";
    bool log_json = false;

    const Limits& limits_for(const std::string& user) const;
};

// base_dir resolves relative file paths (the config file's directory).
Config parse_config(const std::string& toml_text, const std::string& base_dir = {});
Config load_config(const std::string& path);

bool is_loopback_host(const std::string& host);

}  // namespace opca::gateway
