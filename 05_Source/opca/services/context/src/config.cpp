#include "opca/context/config.hpp"

#include "opca/common/keys.hpp"

#include <toml++/toml.hpp>

#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>

namespace opca::context {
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
    } else if constexpr (std::is_floating_point_v<T>) {
        if (auto v = node->value<double>()) { out = static_cast<T>(*v); return; }
    } else if constexpr (std::is_integral_v<T>) {
        if (auto v = node->value<int64_t>()) {
            if (*v < 0) throw ConfigError(where + "." + key + " must not be negative");
            out = static_cast<T>(*v);
            return;
        }
    }
    throw ConfigError(where + "." + key + " has the wrong type");
}

void read_list(const toml::table& t, const char* key, std::vector<std::string>& out, const std::string& where) {
    const auto* node = t.get(key);
    if (!node) return;
    if (!node->is_array()) throw ConfigError(where + "." + key + " must be a list of strings");
    out.clear();
    for (const auto& v : *node->as_array()) {
        const auto s = v.value<std::string>();
        if (!s) throw ConfigError(where + "." + key + " must be a list of strings");
        out.push_back(*s);
    }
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

bool valid_repo_name(const std::string& s) {
    return !s.empty() && s.size() <= 64 &&
           s.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_.") == std::string::npos &&
           s != "." && s != "..";
}

}  // namespace

const std::vector<std::string>& default_extensions() {
    static const std::vector<std::string> e = {".c",   ".h",   ".cc",  ".cpp", ".cxx", ".hh",    ".hpp",  ".hxx", ".ipp",
                                               ".inl", ".py",  ".js",  ".mjs", ".cjs", ".jsx",   ".ts",   ".mts", ".cts",
                                               ".go",  ".java", ".kt", ".rs",  ".cs",  ".rb",    ".php",  ".swift", ".scala",
                                               ".sh",  ".cmake", ".sql", ".proto", ".lua"};
    return e;
}

const std::vector<std::string>& default_exclude_dirs() {
    static const std::vector<std::string> d = {".git", "third_party", "thirdparty", "3rdparty", "vendor", "external",
                                               "node_modules", "build", "dist", "out", "target", ".venv", "venv",
                                               "__pycache__", "site-packages", "bower_components", ".idea", ".vscode"};
    return d;
}

std::vector<std::string> Config::repos_for(const std::string& user) const {
    const auto it = access.find(user);
    if (it != access.end()) return it->second;
    std::vector<std::string> all;
    if (access_default_all) {
        for (const auto& r : repos) all.push_back(r.name);
    }
    return all;
}

Config parse_config(const std::string& toml_text, const std::string& base_dir) {
    toml::table root;
    try {
        root = toml::parse(toml_text);
    } catch (const toml::parse_error& e) {
        throw ConfigError(std::string("TOML syntax error: ") + std::string(e.description()));
    }
    reject_unknown(root, {"server", "index", "chunking", "embeddings", "tokenizer", "retrieval", "budgets", "repos", "access",
                          "security", "log"},
                   "");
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

    if (const auto* s = sub(root, "index")) {
        reject_unknown(*s, {"dir", "refresh_interval_s", "max_file_bytes", "extensions", "exclude_dirs", "compact_deleted_ratio"},
                       "index");
        read(*s, "dir", c.index.dir, "index");
        read(*s, "refresh_interval_s", c.index.refresh_interval_s, "index");
        read(*s, "max_file_bytes", c.index.max_file_bytes, "index");
        read_list(*s, "extensions", c.index.extensions, "index");
        read_list(*s, "exclude_dirs", c.index.exclude_dirs, "index");
        read(*s, "compact_deleted_ratio", c.index.compact_deleted_ratio, "index");
    }
    c.index.dir = resolve(c.index.dir, base_dir);
    if (c.index.extensions.empty()) c.index.extensions = default_extensions();
    if (c.index.exclude_dirs.empty()) c.index.exclude_dirs = default_exclude_dirs();
    require(c.index.refresh_interval_s >= 1, "index.refresh_interval_s must be at least 1");
    require(c.index.max_file_bytes >= 1024, "index.max_file_bytes must be at least 1024");
    require(c.index.compact_deleted_ratio > 0 && c.index.compact_deleted_ratio < 1, "index.compact_deleted_ratio must be in (0, 1)");

    if (const auto* s = sub(root, "chunking")) {
        reject_unknown(*s, {"max_chunk_tokens", "min_chunk_tokens", "window_lines", "overlap_lines"}, "chunking");
        read(*s, "max_chunk_tokens", c.chunking.max_chunk_tokens, "chunking");
        read(*s, "min_chunk_tokens", c.chunking.min_chunk_tokens, "chunking");
        read(*s, "window_lines", c.chunking.window_lines, "chunking");
        read(*s, "overlap_lines", c.chunking.overlap_lines, "chunking");
    }
    require(c.chunking.max_chunk_tokens >= 32, "chunking.max_chunk_tokens must be at least 32");
    require(c.chunking.min_chunk_tokens < c.chunking.max_chunk_tokens, "chunking.min_chunk_tokens must be below max_chunk_tokens");
    require(c.chunking.window_lines >= 5 && c.chunking.overlap_lines < c.chunking.window_lines,
            "chunking.window_lines must be at least 5 and larger than overlap_lines");

    if (const auto* s = sub(root, "embeddings")) {
        reject_unknown(*s, {"kind", "url", "api_key_file", "ca_file", "model", "batch", "timeout_ms", "query_timeout_ms",
                            "lexical_dims", "query_instruction"},
                       "embeddings");
        read(*s, "kind", c.embeddings.kind, "embeddings");
        read(*s, "url", c.embeddings.url, "embeddings");
        read(*s, "api_key_file", c.embeddings.api_key_file, "embeddings");
        read(*s, "ca_file", c.embeddings.ca_file, "embeddings");
        read(*s, "model", c.embeddings.model, "embeddings");
        read(*s, "batch", c.embeddings.batch, "embeddings");
        read(*s, "timeout_ms", c.embeddings.timeout_ms, "embeddings");
        read(*s, "query_timeout_ms", c.embeddings.query_timeout_ms, "embeddings");
        read(*s, "lexical_dims", c.embeddings.lexical_dims, "embeddings");
        read(*s, "query_instruction", c.embeddings.query_instruction, "embeddings");
    }
    c.embeddings.api_key_file = resolve(c.embeddings.api_key_file, base_dir);
    c.embeddings.ca_file = resolve(c.embeddings.ca_file, base_dir);
    require(c.embeddings.kind == "service" || c.embeddings.kind == "lexical", "embeddings.kind must be service or lexical");
    require(c.embeddings.batch >= 1 && c.embeddings.batch <= 256, "embeddings.batch must be 1..256");
    require(c.embeddings.lexical_dims >= 64, "embeddings.lexical_dims must be at least 64");
    if (c.embeddings.kind == "service") {
        require(c.embeddings.url.rfind("http://", 0) == 0 || c.embeddings.url.rfind("https://", 0) == 0,
                "embeddings.url must be http://host:port or https://host:port");
    }

    if (const auto* s = sub(root, "tokenizer")) {
        reject_unknown(*s, {"model_path"}, "tokenizer");
        read(*s, "model_path", c.tokenizer.model_path, "tokenizer");
    }
    c.tokenizer.model_path = resolve(c.tokenizer.model_path, base_dir);

    if (const auto* s = sub(root, "retrieval")) {
        reject_unknown(*s, {"top_k", "candidates", "min_score", "query_prefix_lines", "query_suffix_lines", "workers", "cache_users"},
                       "retrieval");
        read(*s, "top_k", c.retrieval.top_k, "retrieval");
        read(*s, "candidates", c.retrieval.candidates, "retrieval");
        read(*s, "min_score", c.retrieval.min_score, "retrieval");
        read(*s, "query_prefix_lines", c.retrieval.query_prefix_lines, "retrieval");
        read(*s, "query_suffix_lines", c.retrieval.query_suffix_lines, "retrieval");
        read(*s, "workers", c.retrieval.workers, "retrieval");
        read(*s, "cache_users", c.retrieval.cache_users, "retrieval");
    }
    require(c.retrieval.top_k >= 1 && c.retrieval.candidates >= c.retrieval.top_k, "retrieval.candidates must be >= top_k >= 1");
    require(c.retrieval.workers >= 1, "retrieval.workers must be at least 1");

    if (const auto* s = sub(root, "budgets")) {
        reject_unknown(*s, {"fim_tokens", "fim_total_extra_tokens", "chat_tokens"}, "budgets");
        read(*s, "fim_tokens", c.budgets.fim_tokens, "budgets");
        read(*s, "fim_total_extra_tokens", c.budgets.fim_total_extra_tokens, "budgets");
        read(*s, "chat_tokens", c.budgets.chat_tokens, "budgets");
    }
    require(c.budgets.fim_tokens <= c.budgets.fim_total_extra_tokens,
            "budgets.fim_tokens must not exceed fim_total_extra_tokens (opca-inferd drops what does not fit)");

    std::set<std::string> names;
    if (const auto* repos = root.get("repos")) {
        require(repos->is_array_of_tables(), "repos must be [[repos]] tables");
        size_t i = 0;
        for (const auto& node : *repos->as_array()) {
            const std::string where = "repos[" + std::to_string(i++) + "]";
            const auto& t = *node.as_table();
            reject_unknown(t, {"name", "path", "kind", "ref"}, where);
            RepoConfig r;
            read(t, "name", r.name, where);
            read(t, "path", r.path, where);
            read(t, "kind", r.kind, where);
            read(t, "ref", r.ref, where);
            r.path = resolve(r.path, base_dir);
            require(valid_repo_name(r.name), where + ".name must be 1-64 characters of [A-Za-z0-9-_.]");
            require(!r.path.empty(), where + ".path is required");
            require(r.kind == "git" || r.kind == "dir", where + ".kind must be git or dir");
            require(!r.ref.empty() && r.ref.find_first_of(" \t\n;|&$`") == std::string::npos && r.ref[0] != '-',
                    where + ".ref is not a valid ref");
            require(names.insert(r.name).second, "repo name '" + r.name + "' is used twice");
            c.repos.push_back(std::move(r));
        }
    }

    if (const auto* a = sub(root, "access")) {
        std::string def = "all";
        if (const auto* d = a->get("default")) {
            const auto v = d->value<std::string>();
            require(v && (*v == "all" || *v == "none"), "access.default must be all or none");
            def = *v;
        }
        c.access_default_all = def == "all";
        if (const auto* users = sub(*a, "users")) {
            for (const auto& [user, node] : *users) {
                const std::string u(user.str());
                require(valid_scope(u), "access.users: '" + u + "' is not a valid user name");
                require(node.is_array(), "access.users." + u + " must be a list of repo names");
                std::vector<std::string> list;
                for (const auto& v : *node.as_array()) {
                    const auto s = v.value<std::string>();
                    require(s && names.count(*s), "access.users." + u + " names an unknown repo");
                    list.push_back(*s);
                }
                c.access[u] = std::move(list);
            }
        }
        for (const auto& [k, v] : *a) {
            const std::string key(k.str());
            require(key == "default" || key == "users", "unknown key access." + key);
        }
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
    return c;
}

Config load_config(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw ConfigError("cannot read " + path);
    std::stringstream ss;
    ss << in.rdbuf();
    return parse_config(ss.str(), fs::absolute(path).parent_path().string());
}

}  // namespace opca::context
