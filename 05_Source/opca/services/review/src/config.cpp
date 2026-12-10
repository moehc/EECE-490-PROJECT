#include "opca/review/config.hpp"

#include <toml++/toml.hpp>

#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>

namespace opca::review {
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

}  // namespace

Config parse_config(const std::string& toml_text, const std::string& base_dir) {
    toml::table root;
    try {
        root = toml::parse(toml_text);
    } catch (const toml::parse_error& e) {
        throw ConfigError(std::string("TOML syntax error: ") + std::string(e.description()));
    }
    reject_unknown(root, {"server", "review", "analyzers", "llm", "security", "log"}, "");
    Config c;
    if (const auto* s = sub(root, "server")) {
        reject_unknown(*s, {"host", "port", "threads", "max_body_bytes", "api_key_file", "tls"}, "server");
        read(*s, "host", c.server.host, "server");
        read(*s, "port", c.server.port, "server");
        read(*s, "threads", c.server.threads, "server");
        read(*s, "max_body_bytes", c.server.max_body_bytes, "server");
        read(*s, "api_key_file", c.server.api_key_file, "server");
        if (const auto* t = sub(*s, "tls")) {
            reject_unknown(*t, {"enabled", "cert_file", "key_file", "client_ca_file"}, "server.tls");
            read(*t, "enabled", c.server.tls.enabled, "server.tls");
            read(*t, "cert_file", c.server.tls.cert_file, "server.tls");
            read(*t, "key_file", c.server.tls.key_file, "server.tls");
            read(*t, "client_ca_file", c.server.tls.client_ca_file, "server.tls");
        }
    }
    c.server.api_key_file = resolve(c.server.api_key_file, base_dir);
    c.server.tls.cert_file = resolve(c.server.tls.cert_file, base_dir);
    c.server.tls.key_file = resolve(c.server.tls.key_file, base_dir);
    c.server.tls.client_ca_file = resolve(c.server.tls.client_ca_file, base_dir);
    require(c.server.port >= 0 && c.server.port <= 65535, "server.port must be 0..65535");
    require(c.server.threads >= 2, "server.threads must be at least 2");
    require(!c.server.tls.enabled || (!c.server.tls.cert_file.empty() && !c.server.tls.key_file.empty()),
            "server.tls needs cert_file and key_file");

    if (const auto* s = sub(root, "review")) {
        reject_unknown(*s, {"work_dir", "sync_max_bytes", "max_files", "max_file_bytes", "max_jobs", "job_ttl_s", "max_findings"}, "review");
        read(*s, "work_dir", c.review.work_dir, "review");
        read(*s, "sync_max_bytes", c.review.sync_max_bytes, "review");
        read(*s, "max_files", c.review.max_files, "review");
        read(*s, "max_file_bytes", c.review.max_file_bytes, "review");
        read(*s, "max_jobs", c.review.max_jobs, "review");
        read(*s, "job_ttl_s", c.review.job_ttl_s, "review");
        read(*s, "max_findings", c.review.max_findings, "review");
    }
    c.review.work_dir = resolve(c.review.work_dir, base_dir);
    require(!c.review.work_dir.empty(), "review.work_dir is required");
    require(c.review.max_files >= 1 && c.review.max_jobs >= 1 && c.review.max_findings >= 1,
            "review.max_files, max_jobs and max_findings must be at least 1");

    if (const auto* s = sub(root, "analyzers")) {
        reject_unknown(*s, {"builtin", "secrets", "clang_tidy", "clang_tidy_checks", "cppcheck", "semgrep", "semgrep_rules", "git",
                            "timeout_s", "cpu_s", "memory_mb", "cxx_std"},
                       "analyzers");
        read(*s, "builtin", c.analyzers.builtin, "analyzers");
        read(*s, "secrets", c.analyzers.secrets, "analyzers");
        read(*s, "clang_tidy", c.analyzers.clang_tidy, "analyzers");
        read(*s, "clang_tidy_checks", c.analyzers.clang_tidy_checks, "analyzers");
        read(*s, "cppcheck", c.analyzers.cppcheck, "analyzers");
        read(*s, "semgrep", c.analyzers.semgrep, "analyzers");
        read(*s, "semgrep_rules", c.analyzers.semgrep_rules, "analyzers");
        read(*s, "git", c.analyzers.git, "analyzers");
        read(*s, "timeout_s", c.analyzers.timeout_s, "analyzers");
        read(*s, "cpu_s", c.analyzers.cpu_s, "analyzers");
        read(*s, "memory_mb", c.analyzers.memory_mb, "analyzers");
        read(*s, "cxx_std", c.analyzers.cxx_std, "analyzers");
    }
    c.analyzers.semgrep_rules = resolve(c.analyzers.semgrep_rules, base_dir);
    require(c.analyzers.semgrep.empty() || !c.analyzers.semgrep_rules.empty(),
            "analyzers.semgrep needs analyzers.semgrep_rules: a local rules directory (the registry would need the network)");
    require(c.analyzers.timeout_s >= 1, "analyzers.timeout_s must be at least 1");
    require(c.analyzers.cxx_std.find_first_not_of("cgnu+0123456789") == std::string::npos, "analyzers.cxx_std looks wrong");

    if (const auto* s = sub(root, "llm")) {
        reject_unknown(*s, {"url", "api_key_file", "ca_file", "max_findings", "context_lines", "max_tokens", "timeout_s", "parallel"}, "llm");
        read(*s, "url", c.llm.url, "llm");
        read(*s, "api_key_file", c.llm.api_key_file, "llm");
        read(*s, "ca_file", c.llm.ca_file, "llm");
        read(*s, "max_findings", c.llm.max_findings, "llm");
        read(*s, "context_lines", c.llm.context_lines, "llm");
        read(*s, "max_tokens", c.llm.max_tokens, "llm");
        read(*s, "timeout_s", c.llm.timeout_s, "llm");
        read(*s, "parallel", c.llm.parallel, "llm");
    }
    c.llm.api_key_file = resolve(c.llm.api_key_file, base_dir);
    c.llm.ca_file = resolve(c.llm.ca_file, base_dir);
    require(c.llm.url.empty() || c.llm.url.rfind("http://", 0) == 0 || c.llm.url.rfind("https://", 0) == 0,
            "llm.url must be http://host:port or https://host:port");
    require(c.llm.parallel >= 1 && c.llm.max_tokens >= 64, "llm.parallel must be >= 1 and llm.max_tokens >= 64");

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
    return c;
}

Config load_config(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw ConfigError("cannot read " + path);
    std::stringstream ss;
    ss << in.rdbuf();
    return parse_config(ss.str(), fs::absolute(path).parent_path().string());
}

}  // namespace opca::review
