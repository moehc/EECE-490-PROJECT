#include "opca/inferd/config.hpp"

#include <toml++/toml.hpp>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>

namespace opca::inferd {
namespace {

namespace fs = std::filesystem;

const std::set<std::string> kRoles = {"fim", "completion", "chat", "review", "embed"};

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
            if (*v < 0 && std::is_unsigned_v<T>) throw ConfigError(where + "." + key + " must not be negative");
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

ModelConfig parse_model(const toml::table& t, size_t index, const std::string& base_dir) {
    const std::string where = "models[" + std::to_string(index) + "]";
    ModelConfig m;
    read(t, "id", m.id, where);
    read(t, "path", m.path, where);
    read(t, "sha256", m.sha256, where);
    read(t, "embedding", m.embedding, where);
    read(t, "pooling", m.pooling, where);
    read(t, "n_gpu_layers", m.n_gpu_layers, where);
    read(t, "slots", m.slots, where);
    read(t, "ctx_per_slot", m.ctx_per_slot, where);
    read(t, "n_batch", m.n_batch, where);
    read(t, "n_ubatch", m.n_ubatch, where);
    read(t, "kv_type", m.kv_type, where);
    read(t, "flash_attn", m.flash_attn, where);
    read(t, "threads", m.threads, where);
    read(t, "max_input_tokens", m.max_input_tokens, where);
    read(t, "chat_template", m.chat_template, where);
    if (const auto* roles = t.get("roles")) {
        const auto* arr = roles->as_array();
        require(arr != nullptr, where + ".roles must be an array of strings");
        for (const auto& r : *arr) {
            auto v = r.value<std::string>();
            require(v.has_value(), where + ".roles must be an array of strings");
            m.roles.push_back(*v);
        }
    }
    if (const auto* lora = t.get("lora")) {
        const auto* arr = lora->as_array();
        require(arr != nullptr, where + ".lora must be an array of tables");
        size_t i = 0;
        for (const auto& item : *arr) {
            const auto* lt = item.as_table();
            require(lt != nullptr, where + ".lora must be an array of tables");
            LoraConfig l;
            const std::string lw = where + ".lora[" + std::to_string(i++) + "]";
            read(*lt, "path", l.path, lw);
            read(*lt, "scale", l.scale, lw);
            read(*lt, "sha256", l.sha256, lw);
            require(!l.path.empty(), lw + ".path is required");
            l.path = resolve(l.path, base_dir);
            m.lora.push_back(std::move(l));
        }
    }
    require(!m.id.empty(), where + ".id is required");
    require(!m.path.empty(), where + ".path is required");
    m.path = resolve(m.path, base_dir);
    require(!m.roles.empty(), where + ".roles must name at least one role");
    for (const auto& r : m.roles) {
        require(kRoles.count(r) == 1, where + ".roles: unknown role '" + r + "'");
    }
    const bool has_embed_role = std::find(m.roles.begin(), m.roles.end(), "embed") != m.roles.end();
    require(m.embedding == has_embed_role, where + ": the embed role and embedding = true go together");
    require(!m.embedding || m.roles.size() == 1, where + ": an embedding model can only have the embed role");
    require(m.pooling == "last" || m.pooling == "mean" || m.pooling == "cls", where + ".pooling must be last, mean or cls");
    require(m.slots >= 1 && m.slots <= 64, where + ".slots must be 1-64");
    require(m.ctx_per_slot >= 256, where + ".ctx_per_slot must be at least 256");
    require(m.n_batch >= 32, where + ".n_batch must be at least 32");
    require(m.n_ubatch >= 32 && m.n_ubatch <= m.n_batch, where + ".n_ubatch must be 32..n_batch");
    require(m.kv_type == "f16" || m.kv_type == "q8_0" || m.kv_type == "q4_0", where + ".kv_type must be f16, q8_0 or q4_0");
    require(m.flash_attn == "auto" || m.flash_attn == "on" || m.flash_attn == "off", where + ".flash_attn must be auto, on or off");
    require(m.threads >= 0, where + ".threads must be >= 0");
    require(!m.embedding ||
                (m.max_input_tokens >= 16 && m.max_input_tokens <= m.n_batch && m.max_input_tokens <= m.ctx_per_slot),
            where + ".max_input_tokens must be 16..min(n_batch, ctx_per_slot)");
    return m;
}

}  // namespace

const ModelConfig* Config::model_for_role(const std::string& role) const {
    for (const auto& m : models) {
        if (std::find(m.roles.begin(), m.roles.end(), role) != m.roles.end()) return &m;
    }
    return nullptr;
}

const ModelConfig* Config::model_by_id(const std::string& id) const {
    for (const auto& m : models) {
        if (m.id == id) return &m;
    }
    return nullptr;
}

Config parse_config(const std::string& toml_text, const std::string& base_dir) {
    toml::table root;
    try {
        root = toml::parse(toml_text);
    } catch (const toml::parse_error& e) {
        std::ostringstream msg;
        msg << "config parse error at line " << e.source().begin.line << ": " << e.description();
        throw ConfigError(msg.str());
    }

    Config c;
    read(root, "log_level", c.log_level, "root");
    read(root, "log_json", c.log_json, "root");
    require(c.log_level == "debug" || c.log_level == "info" || c.log_level == "warn" || c.log_level == "error",
            "log_level must be debug, info, warn or error");

    if (const auto* s = sub(root, "server")) {
        read(*s, "host", c.server.host, "server");
        read(*s, "port", c.server.port, "server");
        read(*s, "threads", c.server.threads, "server");
        read(*s, "max_body_bytes", c.server.max_body_bytes, "server");
        read(*s, "request_timeout_s", c.server.request_timeout_s, "server");
        read(*s, "api_key_file", c.server.api_key_file, "server");
        if (const auto* tls = sub(*s, "tls")) {
            read(*tls, "enabled", c.server.tls.enabled, "server.tls");
            read(*tls, "cert_file", c.server.tls.cert_file, "server.tls");
            read(*tls, "key_file", c.server.tls.key_file, "server.tls");
            read(*tls, "client_ca_file", c.server.tls.client_ca_file, "server.tls");
        }
    }
    c.server.api_key_file = resolve(c.server.api_key_file, base_dir);
    c.server.tls.cert_file = resolve(c.server.tls.cert_file, base_dir);
    c.server.tls.key_file = resolve(c.server.tls.key_file, base_dir);
    c.server.tls.client_ca_file = resolve(c.server.tls.client_ca_file, base_dir);
    require(c.server.port >= 0 && c.server.port <= 65535, "server.port must be 0-65535");
    require(c.server.threads >= 2 && c.server.threads <= 1024, "server.threads must be 2-1024");
    require(c.server.max_body_bytes >= 1024, "server.max_body_bytes must be at least 1024");
    require(c.server.request_timeout_s >= 1, "server.request_timeout_s must be at least 1");
    require(!c.server.tls.enabled || (!c.server.tls.cert_file.empty() && !c.server.tls.key_file.empty()),
            "server.tls.enabled needs cert_file and key_file");

    if (const auto* e = sub(root, "engine")) {
        read(*e, "idle_wait_ms", c.engine.idle_wait_ms, "engine");
        read(*e, "interactive_window_ms", c.engine.interactive_window_ms, "engine");
        read(*e, "prefill_chunk_ms_interactive", c.engine.prefill_chunk_ms_interactive, "engine");
        read(*e, "max_prefill_chunk_ms", c.engine.max_prefill_chunk_ms, "engine");
        read(*e, "chat_max_stall_ms", c.engine.chat_max_stall_ms, "engine");
        read(*e, "cache_reuse_min_chunk", c.engine.cache_reuse_min_chunk, "engine");
        read(*e, "max_queue", c.engine.max_queue, "engine");
    }
    require(c.engine.idle_wait_ms >= 1, "engine.idle_wait_ms must be at least 1");
    require(c.engine.prefill_chunk_ms_interactive >= 1, "engine.prefill_chunk_ms_interactive must be at least 1");
    require(c.engine.max_prefill_chunk_ms >= 0, "engine.max_prefill_chunk_ms must be >= 0");
    require(c.engine.chat_max_stall_ms >= 1, "engine.chat_max_stall_ms must be at least 1");
    require(c.engine.cache_reuse_min_chunk >= 0, "engine.cache_reuse_min_chunk must be >= 0");
    require(c.engine.max_queue >= 1, "engine.max_queue must be at least 1");

    if (const auto* f = sub(root, "fim")) {
        read(*f, "max_prefix_tokens", c.fim.max_prefix_tokens, "fim");
        read(*f, "max_suffix_tokens", c.fim.max_suffix_tokens, "fim");
        read(*f, "max_extra_tokens", c.fim.max_extra_tokens, "fim");
        read(*f, "cold_prefill_budget_ms", c.fim.cold_prefill_budget_ms, "fim");
        read(*f, "cold_prompt_tokens_default", c.fim.cold_prompt_tokens_default, "fim");
        read(*f, "default_n_predict", c.fim.default_n_predict, "fim");
        read(*f, "max_n_predict", c.fim.max_n_predict, "fim");
        read(*f, "repo_name", c.fim.repo_name, "fim");
    }
    require(c.fim.max_prefix_tokens >= 16, "fim.max_prefix_tokens must be at least 16");
    require(c.fim.max_suffix_tokens >= 0, "fim.max_suffix_tokens must be >= 0");
    require(c.fim.max_extra_tokens >= 0, "fim.max_extra_tokens must be >= 0");
    require(c.fim.cold_prefill_budget_ms >= 0, "fim.cold_prefill_budget_ms must be >= 0");
    require(c.fim.cold_prompt_tokens_default >= 64, "fim.cold_prompt_tokens_default must be at least 64");
    require(c.fim.default_n_predict >= 1 && c.fim.default_n_predict <= c.fim.max_n_predict,
            "fim.default_n_predict must be 1..max_n_predict");

    if (const auto* ch = sub(root, "chat")) {
        read(*ch, "default_n_predict", c.chat.default_n_predict, "chat");
        read(*ch, "max_n_predict", c.chat.max_n_predict, "chat");
    }
    require(c.chat.default_n_predict >= 1 && c.chat.default_n_predict <= c.chat.max_n_predict,
            "chat.default_n_predict must be 1..max_n_predict");

    if (const auto* sec = sub(root, "security")) {
        std::string mode = "required";
        read(*sec, "seccomp", mode, "security");
        if (!sandbox::parse_mode(mode, c.seccomp)) {
            throw ConfigError("security.seccomp must be off, best_effort, required or strict");
        }
    }

    const auto* models = root.get("models");
    require(models != nullptr && models->is_array_of_tables(), "at least one [[models]] table is required");
    size_t i = 0;
    for (const auto& node : *models->as_array()) {
        c.models.push_back(parse_model(*node.as_table(), i++, base_dir));
    }
    std::set<std::string> ids;
    std::set<std::string> roles;
    for (const auto& m : c.models) {
        require(ids.insert(m.id).second, "duplicate model id '" + m.id + "'");
        for (const auto& r : m.roles) {
            require(roles.insert(r).second, "role '" + r + "' is assigned to more than one model");
        }
    }
    return c;
}

Config load_config(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw ConfigError("cannot read config file " + path);
    std::stringstream ss;
    ss << in.rdbuf();
    const auto dir = fs::absolute(fs::path(path)).parent_path().string();
    return parse_config(ss.str(), dir);
}

}  // namespace opca::inferd
