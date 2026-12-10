#include "opca/gateway/config.hpp"

#include "opca/common/keys.hpp"

#include <toml++/toml.hpp>

#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>

namespace opca::gateway {
namespace {

namespace fs = std::filesystem;

std::string resolve(const std::string& path, const std::string& base_dir) {
    if (path.empty() || base_dir.empty()) return path;
    const fs::path p(path);
    return p.is_absolute() ? path : (fs::path(base_dir) / p).lexically_normal().string();
}

template <typename T>
void read(const toml::table& t, const char* key, T& out, const std::string& where) {
    const auto* node = t.get(key);
    if (!node) return;
    if constexpr (std::is_same_v<T, bool>) {
        if (auto v = node->value<bool>()) { out = *v; return; }
    } else if constexpr (std::is_same_v<T, std::string>) {
        if (auto v = node->value<std::string>()) { out = *v; return; }
    } else if constexpr (std::is_integral_v<T>) {
        if (auto v = node->value<int64_t>()) {
            if (*v < 0) throw ConfigError(where + "." + key + " must not be negative");
            out = static_cast<T>(*v);
            return;
        }
    }
    throw ConfigError(where + "." + key + " has the wrong type");
}

const toml::table* sub(const toml::table& t, const char* key) {
    const auto* node = t.get(key);
    if (!node) return nullptr;
    if (!node->is_table()) throw ConfigError(std::string(key) + " must be a table");
    return node->as_table();
}

void require(bool cond, const std::string& message) {
    if (!cond) throw ConfigError(message);
}

void reject_unknown(const toml::table& t, const std::set<std::string>& known, const std::string& where) {
    for (const auto& [k, v] : t) {
        if (!known.count(std::string(k.str()))) {
            throw ConfigError("unknown key " + (where.empty() ? std::string() : where + ".") + std::string(k.str()));
        }
    }
}

void read_limits(const toml::table& t, Limits& l, const std::string& where) {
    reject_unknown(t,
                   {"requests_per_minute", "completion_tokens_per_minute", "prompt_tokens_per_minute", "max_concurrent",
                    "max_tokens_per_request", "users"},
                   where);
    read(t, "requests_per_minute", l.requests_per_minute, where);
    read(t, "completion_tokens_per_minute", l.completion_tokens_per_minute, where);
    read(t, "prompt_tokens_per_minute", l.prompt_tokens_per_minute, where);
    read(t, "max_concurrent", l.max_concurrent, where);
    read(t, "max_tokens_per_request", l.max_tokens_per_request, where);
    require(l.requests_per_minute >= 1, where + ".requests_per_minute must be at least 1");
    require(l.max_concurrent >= 1, where + ".max_concurrent must be at least 1");
    require(l.max_tokens_per_request >= 1, where + ".max_tokens_per_request must be at least 1");
}

void parse_url(BackendConfig& b, const std::string& where) {
    const auto sep = b.url.find("://");
    require(sep != std::string::npos, where + ".url must look like http://host:port or https://host:port");
    b.scheme = b.url.substr(0, sep);
    require(b.scheme == "http" || b.scheme == "https", where + ".url scheme must be http or https");
    std::string rest = b.url.substr(sep + 3);
    if (!rest.empty() && rest.back() == '/') rest.pop_back();
    require(rest.find('/') == std::string::npos, where + ".url must not have a path");
    require(rest.find('@') == std::string::npos, where + ".url must not contain credentials");
    std::string port_text;
    if (!rest.empty() && rest.front() == '[') {  // [v6]:port
        const auto close = rest.find(']');
        require(close != std::string::npos, where + ".url has an unterminated IPv6 address");
        b.host = rest.substr(1, close - 1);
        if (close + 1 < rest.size()) {
            require(rest[close + 1] == ':', where + ".url is malformed");
            port_text = rest.substr(close + 2);
        }
    } else {
        const auto colon = rest.rfind(':');
        b.host = rest.substr(0, colon);
        if (colon != std::string::npos) port_text = rest.substr(colon + 1);
    }
    require(!b.host.empty(), where + ".url has no host");
    if (port_text.empty()) {
        b.port = b.scheme == "https" ? 443 : 80;
    } else {
        require(port_text.find_first_not_of("0123456789") == std::string::npos && port_text.size() <= 5,
                where + ".url has a bad port");
        b.port = std::stoi(port_text);
        require(b.port >= 1 && b.port <= 65535, where + ".url has a bad port");
    }
}

BackendConfig parse_backend(const toml::table& t, size_t index, const std::string& base_dir) {
    const std::string where = "backends[" + std::to_string(index) + "]";
    reject_unknown(t,
                   {"name", "url", "roles", "tier", "api_key_file", "ca_file", "client_cert_file", "client_key_file",
                    "connect_timeout_ms"},
                   where);
    BackendConfig b;
    read(t, "name", b.name, where);
    read(t, "url", b.url, where);
    read(t, "tier", b.tier, where);
    read(t, "api_key_file", b.api_key_file, where);
    read(t, "ca_file", b.ca_file, where);
    read(t, "client_cert_file", b.client_cert_file, where);
    read(t, "client_key_file", b.client_key_file, where);
    read(t, "connect_timeout_ms", b.connect_timeout_ms, where);
    b.api_key_file = resolve(b.api_key_file, base_dir);
    b.ca_file = resolve(b.ca_file, base_dir);
    b.client_cert_file = resolve(b.client_cert_file, base_dir);
    b.client_key_file = resolve(b.client_key_file, base_dir);
    require(!b.name.empty() && valid_scope(b.name), where + ".name must be 1-128 characters of [A-Za-z0-9-_.@:]");
    parse_url(b, where);
    const auto* roles = t.get("roles");
    require(roles && roles->is_array(), where + ".roles must be a list such as [\"completion\", \"chat\"]");
    for (const auto& r : *roles->as_array()) {
        const auto v = r.value<std::string>();
        Role role{};
        require(v && parse_role(*v, role), where + ".roles entries must be completion, chat, embed, review or context");
        b.roles.push_back(role);
    }
    require(!b.roles.empty(), where + ".roles must not be empty");
    require(b.connect_timeout_ms >= 10, where + ".connect_timeout_ms must be at least 10");
    require(b.client_cert_file.empty() == b.client_key_file.empty(),
            where + ": client_cert_file and client_key_file go together");
    if (b.scheme == "http") {
        require(b.ca_file.empty() && b.client_cert_file.empty(), where + ": ca_file and client certificates need an https url");
    }
    return b;
}

}  // namespace

const char* role_name(Role role) {
    switch (role) {
        case Role::Completion: return "completion";
        case Role::Chat: return "chat";
        case Role::Embed: return "embed";
        case Role::Review: return "review";
        case Role::Context: return "context";
    }
    return "?";
}

bool parse_role(const std::string& text, Role& out) {
    if (text == "completion") out = Role::Completion;
    else if (text == "chat") out = Role::Chat;
    else if (text == "embed") out = Role::Embed;
    else if (text == "review") out = Role::Review;
    else if (text == "context") out = Role::Context;
    else return false;
    return true;
}

bool is_loopback_host(const std::string& host) {
    return host == "127.0.0.1" || host == "::1" || host == "localhost" || host.rfind("127.", 0) == 0;
}

const Limits& Config::limits_for(const std::string& user) const {
    const auto it = user_limits.find(user);
    return it == user_limits.end() ? limits : it->second;
}

Config parse_config(const std::string& toml_text, const std::string& base_dir) {
    toml::table root;
    try {
        root = toml::parse(toml_text);
    } catch (const toml::parse_error& e) {
        throw ConfigError(std::string("TOML syntax error: ") + std::string(e.description()));
    }
    reject_unknown(root, {"server", "auth", "limits", "audit", "health", "retry_after", "context", "metrics", "backends", "security", "log"},
                   "");
    Config c;

    if (const auto* s = sub(root, "server")) {
        reject_unknown(*s, {"host", "port", "threads", "max_body_bytes", "request_timeout_s", "allow_plaintext", "tls"},
                       "server");
        read(*s, "host", c.server.host, "server");
        read(*s, "port", c.server.port, "server");
        read(*s, "threads", c.server.threads, "server");
        read(*s, "max_body_bytes", c.server.max_body_bytes, "server");
        read(*s, "request_timeout_s", c.server.request_timeout_s, "server");
        read(*s, "allow_plaintext", c.server.allow_plaintext, "server");
        if (const auto* t = sub(*s, "tls")) {
            reject_unknown(*t, {"enabled", "cert_file", "key_file", "client_ca_file"}, "server.tls");
            read(*t, "enabled", c.server.tls.enabled, "server.tls");
            read(*t, "cert_file", c.server.tls.cert_file, "server.tls");
            read(*t, "key_file", c.server.tls.key_file, "server.tls");
            read(*t, "client_ca_file", c.server.tls.client_ca_file, "server.tls");
        }
    }
    auto& tls = c.server.tls;
    tls.cert_file = resolve(tls.cert_file, base_dir);
    tls.key_file = resolve(tls.key_file, base_dir);
    tls.client_ca_file = resolve(tls.client_ca_file, base_dir);
    require(c.server.port >= 0 && c.server.port <= 65535, "server.port must be 0..65535");
    require(c.server.threads >= 2 && c.server.threads <= 1024, "server.threads must be 2..1024");
    require(c.server.max_body_bytes >= 1024, "server.max_body_bytes must be at least 1024");
    require(c.server.request_timeout_s >= 1, "server.request_timeout_s must be at least 1");
    if (tls.enabled) {
        require(!tls.cert_file.empty() && !tls.key_file.empty(), "server.tls.cert_file and key_file are required");
    } else {
        require(c.server.allow_plaintext,
                "server.tls.enabled = false needs server.allow_plaintext = true (and is only allowed on loopback)");
        require(is_loopback_host(c.server.host),
                "plaintext HTTP is only allowed on a loopback address; enable server.tls for " + c.server.host);
        require(tls.client_ca_file.empty(), "server.tls.client_ca_file needs TLS");
    }

    if (const auto* a = sub(root, "auth")) {
        reject_unknown(*a, {"mode", "key_file"}, "auth");
        std::string mode = "key";
        read(*a, "mode", mode, "auth");
        if (mode == "key") c.auth.mode = AuthMode::Key;
        else if (mode == "cert") c.auth.mode = AuthMode::Cert;
        else if (mode == "key_or_cert") c.auth.mode = AuthMode::KeyOrCert;
        else if (mode == "key_and_cert") c.auth.mode = AuthMode::KeyAndCert;
        else throw ConfigError("auth.mode must be key, cert, key_or_cert or key_and_cert");
        read(*a, "key_file", c.auth.key_file, "auth");
        c.auth.key_file = resolve(c.auth.key_file, base_dir);
    }
    const bool uses_keys = c.auth.mode != AuthMode::Cert;
    const bool uses_certs = c.auth.mode != AuthMode::Key;
    require(!uses_keys || !c.auth.key_file.empty(), "auth.key_file is required for auth.mode " +
                                                        std::string(c.auth.mode == AuthMode::Key ? "key" : "with keys"));
    require(!uses_certs || !tls.client_ca_file.empty(),
            "auth.mode with certificates needs server.tls.client_ca_file (the CA that issues developer certificates)");

    if (const auto* l = sub(root, "limits")) {
        read_limits(*l, c.limits, "limits");
        if (const auto* users = sub(*l, "users")) {
            for (const auto& [name, node] : *users) {
                const std::string user(name.str());
                require(node.is_table(), "limits.users." + user + " must be a table");
                Limits ul = c.limits;  // overrides start from the defaults
                read_limits(*node.as_table(), ul, "limits.users." + user);
                c.user_limits[user] = ul;
            }
        }
    }

    if (const auto* a = sub(root, "audit")) {
        reject_unknown(*a, {"path", "max_bytes", "fsync"}, "audit");
        read(*a, "path", c.audit.path, "audit");
        read(*a, "max_bytes", c.audit.max_bytes, "audit");
        read(*a, "fsync", c.audit.fsync, "audit");
    }
    c.audit.path = resolve(c.audit.path, base_dir);
    require(!c.audit.path.empty(), "audit.path is required");
    require(c.audit.max_bytes >= 4096, "audit.max_bytes must be at least 4096");

    if (const auto* h = sub(root, "health")) {
        reject_unknown(*h, {"interval_ms", "timeout_ms", "failure_threshold"}, "health");
        read(*h, "interval_ms", c.health.interval_ms, "health");
        read(*h, "timeout_ms", c.health.timeout_ms, "health");
        read(*h, "failure_threshold", c.health.failure_threshold, "health");
    }
    require(c.health.interval_ms >= 50, "health.interval_ms must be at least 50");
    require(c.health.timeout_ms >= 10, "health.timeout_ms must be at least 10");
    require(c.health.failure_threshold >= 1, "health.failure_threshold must be at least 1");

    if (const auto* r = sub(root, "retry_after")) {
        reject_unknown(*r, {"completion_s", "chat_s"}, "retry_after");
        read(*r, "completion_s", c.retry_after.completion_s, "retry_after");
        read(*r, "chat_s", c.retry_after.chat_s, "retry_after");
    }

    if (const auto* x = sub(root, "context")) {
        reject_unknown(*x, {"completion_timeout_ms", "chat_timeout_ms"}, "context");
        read(*x, "completion_timeout_ms", c.context.completion_timeout_ms, "context");
        read(*x, "chat_timeout_ms", c.context.chat_timeout_ms, "context");
    }
    require(c.context.completion_timeout_ms >= 1 && c.context.chat_timeout_ms >= 1, "context timeouts must be at least 1 ms");

    if (const auto* m = sub(root, "metrics")) {
        reject_unknown(*m, {"host", "port"}, "metrics");
        read(*m, "host", c.metrics.host, "metrics");
        read(*m, "port", c.metrics.port, "metrics");
    }

    if (const auto* s = sub(root, "security")) {
        reject_unknown(*s, {"sandbox"}, "security");
        std::string mode = "required";
        read(*s, "sandbox", mode, "security");
        require(sandbox::parse_mode(mode, c.sandbox), "security.sandbox must be off, best_effort, required or strict");
    }

    if (const auto* l = sub(root, "log")) {
        reject_unknown(*l, {"level", "json"}, "log");
        read(*l, "level", c.log_level, "log");
        read(*l, "json", c.log_json, "log");
    }

    const auto* backends = root.get("backends");
    require(backends && backends->is_array_of_tables(), "at least one [[backends]] table is required");
    std::set<std::string> names;
    size_t i = 0;
    for (const auto& node : *backends->as_array()) {
        auto b = parse_backend(*node.as_table(), i++, base_dir);
        require(names.insert(b.name).second, "backend name '" + b.name + "' is used twice");
        c.backends.push_back(std::move(b));
    }
    return c;
}

Config load_config(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw ConfigError("cannot read " + path);
    std::stringstream ss;
    ss << in.rdbuf();
    const auto dir = fs::absolute(path).parent_path().string();
    return parse_config(ss.str(), dir);
}

}  // namespace opca::gateway
