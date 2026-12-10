#include "opca/inferd/protocol.hpp"

#include "opca/common/fim_text.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <random>
#include <set>

namespace opca::inferd::protocol {
namespace {

constexpr size_t kMaxStopStrings = 32;  // IDE clients send a dozen (Continue: template + language stops)
constexpr size_t kMaxStopLength = 256;
constexpr size_t kMaxExtraChunks = 64;
constexpr size_t kMaxEmbedInputs = 256;
constexpr size_t kMaxMessages = 1024;

bool present(const json& b, const char* key) { return b.contains(key) && !b.at(key).is_null(); }

double number(const json& b, const char* key, double def, double lo, double hi) {
    if (!present(b, key)) return def;
    const auto& v = b.at(key);
    if (!v.is_number()) throw ApiError(400, std::string(key) + " must be a number", key);
    const double d = v.get<double>();
    if (!std::isfinite(d) || d < lo || d > hi) {
        throw ApiError(400, std::string(key) + " must be between " + json(lo).dump() + " and " + json(hi).dump(), key);
    }
    return d;
}

int64_t integer(const json& b, const char* key, int64_t def, int64_t lo, int64_t hi) {
    if (!present(b, key)) return def;
    const auto& v = b.at(key);
    if (!v.is_number_integer()) throw ApiError(400, std::string(key) + " must be an integer", key);
    const auto i = v.get<int64_t>();
    if (i < lo || i > hi) {
        throw ApiError(400, std::string(key) + " must be between " + std::to_string(lo) + " and " + std::to_string(hi), key);
    }
    return i;
}

bool boolean(const json& b, const char* key, bool def) {
    if (!present(b, key)) return def;
    if (!b.at(key).is_boolean()) throw ApiError(400, std::string(key) + " must be a boolean", key);
    return b.at(key).get<bool>();
}

std::string string(const json& b, const char* key, const std::string& def = {}) {
    if (!present(b, key)) return def;
    if (!b.at(key).is_string()) throw ApiError(400, std::string(key) + " must be a string", key);
    return b.at(key).get<std::string>();
}

std::vector<std::string> stop_strings(const json& b) {
    std::vector<std::string> out;
    if (!present(b, "stop")) return out;
    const auto& v = b.at("stop");
    if (v.is_string()) {
        out.push_back(v.get<std::string>());
    } else if (v.is_array()) {
        for (const auto& s : v) {
            if (!s.is_string()) throw ApiError(400, "stop must be a string or an array of strings", "stop");
            out.push_back(s.get<std::string>());
        }
    } else {
        throw ApiError(400, "stop must be a string or an array of strings", "stop");
    }
    if (out.size() > kMaxStopStrings) throw ApiError(400, "at most 32 stop strings are allowed", "stop");
    for (const auto& s : out) {
        if (s.size() > kMaxStopLength) throw ApiError(400, "a stop string is longer than 256 bytes", "stop");
    }
    out.erase(std::remove(out.begin(), out.end(), std::string()), out.end());
    return out;
}

SamplingParams sampling(const json& b, SamplingParams d) {
    d.temperature = static_cast<float>(number(b, "temperature", d.temperature, 0.0, 2.0));
    d.top_p = static_cast<float>(number(b, "top_p", d.top_p, 0.0, 1.0));
    if (d.top_p <= 0.0f) d.top_p = 1e-6f;  // OpenAI accepts 0: only the most likely token
    d.top_k = static_cast<int>(integer(b, "top_k", d.top_k, 0, 1000));
    d.min_p = static_cast<float>(number(b, "min_p", d.min_p, 0.0, 1.0));
    d.repeat_penalty = static_cast<float>(number(b, "repeat_penalty", d.repeat_penalty, 0.1, 2.0));
    d.repeat_last_n = static_cast<int>(integer(b, "repeat_last_n", d.repeat_last_n, 0, 4096));
    d.presence_penalty = static_cast<float>(number(b, "presence_penalty", d.presence_penalty, -2.0, 2.0));
    d.frequency_penalty = static_cast<float>(number(b, "frequency_penalty", d.frequency_penalty, -2.0, 2.0));
    if (present(b, "seed")) {
        const auto& s = b.at("seed");
        if (!s.is_number_integer()) throw ApiError(400, "seed must be an integer", "seed");
        const auto v = s.get<int64_t>();
        d.seed = v < 0 ? 0xFFFFFFFFu : static_cast<uint32_t>(v & 0xFFFFFFFF);
    }
    d.grammar = string(b, "grammar", d.grammar);
    d.ignore_eos = boolean(b, "ignore_eos", d.ignore_eos);
    if (present(b, "samplers")) {
        static const std::set<std::string> kKnown = {"penalties", "top_k", "top_p", "min_p", "temperature", "infill"};
        const auto& v = b.at("samplers");
        if (!v.is_array()) throw ApiError(400, "samplers must be an array of names", "samplers");
        d.samplers.clear();
        for (const auto& s : v) {
            if (!s.is_string() || kKnown.count(s.get<std::string>()) == 0) {
                throw ApiError(400, "samplers may contain penalties, top_k, top_p, min_p, temperature, infill", "samplers");
            }
            d.samplers.push_back(s.get<std::string>());
        }
    }
    return d;
}

SamplingParams fim_defaults() {
    SamplingParams s;
    s.temperature = 0.2f;
    s.top_k = 40;
    s.top_p = 0.95f;
    s.min_p = 0.05f;
    return s;
}

SamplingParams chat_defaults() {
    // Qwen2.5 instruct generation_config values.
    SamplingParams s;
    s.temperature = 0.7f;
    s.top_k = 20;
    s.top_p = 0.8f;
    s.min_p = 0.0f;
    s.repeat_penalty = 1.05f;
    return s;
}

void reject_unsupported(const json& b) {
    if (present(b, "n") && !(b.at("n").is_number_integer() && b.at("n").get<int64_t>() == 1)) {
        throw ApiError(400, "only n = 1 is supported", "n");
    }
    if (present(b, "best_of") && !(b.at("best_of").is_number_integer() && b.at("best_of").get<int64_t>() == 1)) {
        throw ApiError(400, "only best_of = 1 is supported", "best_of");
    }
    if (boolean(b, "echo", false)) throw ApiError(400, "echo is not supported", "echo");
    if (present(b, "logprobs")) {
        const auto& v = b.at("logprobs");
        if (!((v.is_boolean() && !v.get<bool>()) || (v.is_number_integer() && v.get<int64_t>() == 0))) {
            throw ApiError(400, "logprobs are not supported", "logprobs");
        }
    }
    if (present(b, "tools") || present(b, "functions") || present(b, "tool_choice")) {
        throw ApiError(400, "tool calling is not supported", "tools");
    }
    if (present(b, "response_format")) {
        const auto& rf = b.at("response_format");
        if (!(rf.is_object() && rf.value("type", "") == "text")) {
            throw ApiError(400, "only response_format type 'text' is supported", "response_format");
        }
    }
}

void stream_options(const json& b, GenPlan& plan) {
    plan.stream = boolean(b, "stream", false);
    if (present(b, "stream_options")) {
        const auto& so = b.at("stream_options");
        if (!so.is_object()) throw ApiError(400, "stream_options must be an object", "stream_options");
        plan.include_usage = boolean(so, "include_usage", false);
    }
}

// Takes the role by value: a reference parameter bound to a temporary would trip -Wdangling-reference.
const Model& model_for(const Engine& engine, std::string_view role_name) {
    const std::string role(role_name);
    if (!engine.ready()) throw ApiError(503, "models are still loading", {}, "server_busy");
    const Model* m = engine.model_for_role(role);
    if (!m) throw ApiError(404, "no model is configured for role '" + role + "'", "model", "not_found_error");
    return *m;
}

int max_tokens(const json& b, const char* key, int def, int max) {
    if (!present(b, key)) return def;
    const auto& v = b.at(key);
    if (!v.is_number_integer()) throw ApiError(400, std::string(key) + " must be an integer", key);
    const auto n = v.get<int64_t>();
    if (n < 0) return max;  // llama.cpp convention: -1 = as many as allowed
    return static_cast<int>(std::min<int64_t>(n, max));
}

std::vector<FimChunk> extra_chunks(const json& b) {
    std::vector<FimChunk> out;
    if (!present(b, "input_extra")) return out;
    const auto& v = b.at("input_extra");
    if (!v.is_array()) throw ApiError(400, "input_extra must be an array of {filename, text}", "input_extra");
    if (v.size() > kMaxExtraChunks) throw ApiError(400, "input_extra has more than 64 chunks", "input_extra");
    for (const auto& c : v) {
        if (!c.is_object()) throw ApiError(400, "input_extra must be an array of {filename, text}", "input_extra");
        FimChunk chunk;
        chunk.filename = string(c, "filename");
        chunk.text = string(c, "text");
        out.push_back(std::move(chunk));
    }
    return out;
}

GenPlan fim_plan(Format format, FimInput in, const json& b, const Engine& engine, const Caller& caller, int n_predict) {
    const auto& cfg = engine.config();
    const Model& m = model_for(engine, "fim");
    in.repo = cfg.fim.repo_name;
    FimBudget budget;
    budget.max_prefix = cfg.fim.max_prefix_tokens;
    budget.max_suffix = cfg.fim.max_suffix_tokens;
    budget.max_extra = cfg.fim.max_extra_tokens;
    budget.max_total = m.n_ctx_slot() - n_predict;
    FimPrompt fp;
    try {
        fp = build_fim_prompt(in, m.fim_special(), budget,
                              [&m](std::string_view s) { return m.tokenize(s, false, false); });
    } catch (const std::invalid_argument& e) {
        throw ApiError(400, std::string("model '") + m.id() + "' cannot fill in the middle: " + e.what());
    }
    GenPlan plan;
    plan.format = format;
    plan.model_id = m.id();
    auto& r = plan.req;
    r.role = "fim";
    r.priority = (n_predict == 0 || caller.background) ? Priority::Background : Priority::Interactive;
    r.scope = caller.scope;
    r.client = caller.client;
    r.prompt = fp.tokens;
    r.fim = std::move(fp);
    r.n_predict = n_predict;
    r.sampling = sampling(b, fim_defaults());
    r.stop.stop_strings = stop_strings(b);
    r.stop.n_indent = static_cast<int>(integer(b, "n_indent", 0, 0, 256));
    r.stop.t_max_predict_ms = static_cast<int>(integer(b, "t_max_predict_ms", 0, -1, 600000));
    if (r.stop.t_max_predict_ms < 0) r.stop.t_max_predict_ms = 0;
    return plan;
}

}  // namespace

namespace {

// A FIM request from a prompt the client templated itself (<|fim_prefix|>...<|fim_middle|>).
FimInput fim_from_text(FimText ft, const json& b) {
    FimInput in;
    in.prefix = std::move(ft.prefix);
    in.suffix = std::move(ft.suffix);
    in.filename = present(b, "filename") ? string(b, "filename") : ft.filename;
    // Extra context: chunks sent alongside (repository context) first, the client's own files last
    // (the most relevant, kept when the extra budget is tight).
    in.extra = extra_chunks(b);
    for (auto& [name, text] : ft.extra) in.extra.push_back({std::move(name), std::move(text)});
    if (in.extra.size() > kMaxExtraChunks) in.extra.erase(in.extra.begin(), in.extra.end() - static_cast<std::ptrdiff_t>(kMaxExtraChunks));
    return in;
}

}  // namespace

GenPlan parse_completions(const json& b, const Engine& engine, const Caller& caller) {
    if (!b.is_object()) throw ApiError(400, "the request body must be a JSON object");
    reject_unsupported(b);
    std::string prompt;
    if (present(b, "prompt")) {
        const auto& p = b.at("prompt");
        if (p.is_string()) {
            prompt = p.get<std::string>();
        } else if (p.is_array() && p.size() == 1 && p[0].is_string()) {
            prompt = p[0].get<std::string>();
        } else {
            throw ApiError(400, "prompt must be a string", "prompt");
        }
    }
    const auto& cfg = engine.config();
    GenPlan plan;
    if (present(b, "suffix")) {
        const int n_predict = max_tokens(b, "max_tokens", cfg.fim.default_n_predict, cfg.fim.max_n_predict);
        FimInput in;
        in.prefix = std::move(prompt);
        in.suffix = string(b, "suffix");
        in.extra = extra_chunks(b);
        in.filename = string(b, "filename");
        plan = fim_plan(Format::Completion, std::move(in), b, engine, caller, n_predict);
    } else if (auto ft = parse_fim_text(prompt); ft && engine.model_for_role("fim")) {
        const int n_predict = max_tokens(b, "max_tokens", cfg.fim.default_n_predict, cfg.fim.max_n_predict);
        plan = fim_plan(Format::Completion, fim_from_text(std::move(*ft), b), b, engine, caller, n_predict);
    } else {
        if (prompt.empty()) throw ApiError(400, "prompt is required", "prompt");
        const char* role = engine.model_for_role("completion") ? "completion" : "fim";
        const Model& m = model_for(engine, role);
        const int n_predict = max_tokens(b, "max_tokens", cfg.fim.default_n_predict, cfg.fim.max_n_predict);
        plan.format = Format::Completion;
        plan.model_id = m.id();
        auto& r = plan.req;
        r.role = role;
        r.priority = (n_predict == 0 || caller.background) ? Priority::Background : Priority::Interactive;
        r.scope = caller.scope;
        r.client = caller.client;
        // Raw completions carry client-built templates, so special-token text is parsed.
        r.prompt = m.tokenize(prompt, true, true);
        r.n_predict = n_predict;
        r.sampling = sampling(b, fim_defaults());
        r.stop.stop_strings = stop_strings(b);
        r.stop.n_indent = static_cast<int>(integer(b, "n_indent", 0, 0, 256));
        r.stop.t_max_predict_ms = std::max(0, static_cast<int>(integer(b, "t_max_predict_ms", 0, -1, 600000)));
    }
    stream_options(b, plan);
    return plan;
}

GenPlan parse_infill(const json& b, const Engine& engine, const Caller& caller) {
    if (!b.is_object()) throw ApiError(400, "the request body must be a JSON object");
    const auto& cfg = engine.config();
    FimInput in;
    in.prefix = string(b, "input_prefix");
    in.suffix = string(b, "input_suffix");
    in.prompt = string(b, "prompt");
    in.extra = extra_chunks(b);
    in.filename = string(b, "filename");
    int n_predict = cfg.fim.default_n_predict;
    if (present(b, "n_predict")) n_predict = max_tokens(b, "n_predict", n_predict, cfg.fim.max_n_predict);
    else n_predict = max_tokens(b, "max_tokens", n_predict, cfg.fim.max_n_predict);
    GenPlan plan = fim_plan(Format::Infill, std::move(in), b, engine, caller, n_predict);
    plan.stream = boolean(b, "stream", false);
    return plan;
}

GenPlan parse_completion_native(const json& b, const Engine& engine, const Caller& caller) {
    if (!b.is_object()) throw ApiError(400, "the request body must be a JSON object");
    const auto& cfg = engine.config();
    std::string prompt = string(b, "prompt");
    int n_predict = cfg.fim.default_n_predict;
    if (present(b, "n_predict")) n_predict = max_tokens(b, "n_predict", n_predict, cfg.fim.max_n_predict);
    else n_predict = max_tokens(b, "max_tokens", n_predict, cfg.fim.max_n_predict);
    GenPlan plan;
    if (auto ft = parse_fim_text(prompt); ft && engine.model_for_role("fim")) {
        plan = fim_plan(Format::Infill, fim_from_text(std::move(*ft), b), b, engine, caller, n_predict);
    } else {
        if (prompt.empty()) throw ApiError(400, "prompt is required", "prompt");
        const char* role = engine.model_for_role("completion") ? "completion" : "fim";
        const Model& m = model_for(engine, role);
        plan.format = Format::Infill;  // llama-server's /completion answers in the same shape as /infill
        plan.model_id = m.id();
        auto& r = plan.req;
        r.role = role;
        r.priority = (n_predict == 0 || caller.background) ? Priority::Background : Priority::Interactive;
        r.scope = caller.scope;
        r.client = caller.client;
        r.prompt = m.tokenize(prompt, true, true);
        r.n_predict = n_predict;
        r.sampling = sampling(b, fim_defaults());
        r.stop.stop_strings = stop_strings(b);
        r.stop.n_indent = static_cast<int>(integer(b, "n_indent", 0, 0, 256));
        r.stop.t_max_predict_ms = std::max(0, static_cast<int>(integer(b, "t_max_predict_ms", 0, -1, 600000)));
    }
    plan.stream = boolean(b, "stream", false);
    return plan;
}

GenPlan parse_chat(const json& b, const Engine& engine, const Caller& caller) {
    if (!b.is_object()) throw ApiError(400, "the request body must be a JSON object");
    reject_unsupported(b);
    const auto& cfg = engine.config();
    const Model& m = model_for(engine, caller.chat_role);
    if (!present(b, "messages") || !b.at("messages").is_array() || b.at("messages").empty()) {
        throw ApiError(400, "messages must be a non-empty array", "messages");
    }
    const auto& msgs = b.at("messages");
    if (msgs.size() > kMaxMessages) throw ApiError(400, "too many messages", "messages");
    std::vector<ChatMessage> messages;
    for (const auto& msg : msgs) {
        if (!msg.is_object()) throw ApiError(400, "each message must be an object", "messages");
        std::string role = string(msg, "role");
        if (role == "developer") role = "system";
        if (role != "system" && role != "user" && role != "assistant") {
            throw ApiError(400, "message role must be system, developer, user or assistant", "messages");
        }
        std::string content;
        if (present(msg, "content")) {
            const auto& c = msg.at("content");
            if (c.is_string()) {
                content = c.get<std::string>();
            } else if (c.is_array()) {
                for (const auto& part : c) {
                    if (!part.is_object() || part.value("type", "") != "text" || !part.contains("text") ||
                        !part.at("text").is_string()) {
                        throw ApiError(400, "only text content parts are supported", "messages");
                    }
                    content += part.at("text").get<std::string>();
                }
            } else {
                throw ApiError(400, "message content must be a string or an array of text parts", "messages");
            }
        }
        messages.push_back({std::move(role), std::move(content)});
    }
    std::string text;
    try {
        text = m.format_chat(messages);
    } catch (const std::invalid_argument& e) {
        throw ApiError(400, e.what());
    }

    GenPlan plan;
    plan.format = Format::Chat;
    plan.model_id = m.id();
    auto& r = plan.req;
    r.role = caller.chat_role;
    r.priority = (caller.background || caller.chat_role == "review") ? Priority::Background : Priority::Chat;
    r.scope = caller.scope;
    r.client = caller.client;
    r.prompt = m.tokenize(text, true, true);
    const int room = std::max(0, m.n_ctx_slot() - static_cast<int>(r.prompt.size()));
    const int max_n = std::min(cfg.chat.max_n_predict, room);
    int n_predict = std::min(cfg.chat.default_n_predict, max_n);
    if (present(b, "max_completion_tokens")) n_predict = max_tokens(b, "max_completion_tokens", n_predict, max_n);
    else n_predict = max_tokens(b, "max_tokens", n_predict, max_n);
    if (n_predict == 0 && max_n == 0) {
        throw ApiError(400, "the conversation (" + std::to_string(r.prompt.size()) + " tokens) fills the context of " +
                                std::to_string(m.n_ctx_slot()) + " tokens", "messages");
    }
    r.n_predict = n_predict;
    r.sampling = sampling(b, chat_defaults());
    r.stop.stop_strings = stop_strings(b);
    stream_options(b, plan);
    return plan;
}

EmbedPlan parse_embeddings(const json& b, const Engine& engine, const Caller& caller) {
    if (!b.is_object()) throw ApiError(400, "the request body must be a JSON object");
    const Model& m = model_for(engine, "embed");
    std::vector<std::string> inputs;
    if (!present(b, "input")) throw ApiError(400, "input is required", "input");
    const auto& in = b.at("input");
    if (in.is_string()) {
        inputs.push_back(in.get<std::string>());
    } else if (in.is_array()) {
        for (const auto& s : in) {
            if (!s.is_string()) throw ApiError(400, "input must be a string or an array of strings", "input");
            inputs.push_back(s.get<std::string>());
        }
    } else {
        throw ApiError(400, "input must be a string or an array of strings", "input");
    }
    if (inputs.empty() || inputs.size() > kMaxEmbedInputs) {
        throw ApiError(400, "input must have 1 to 256 entries", "input");
    }
    EmbedPlan plan;
    plan.model_id = m.id();
    plan.req.scope = caller.scope;
    plan.req.client = caller.client;
    plan.req.priority = caller.background ? Priority::Background : Priority::Embed;
    plan.req.dimensions = static_cast<int>(integer(b, "dimensions", 0, 1, m.n_embd()));
    const std::string enc = string(b, "encoding_format", "float");
    if (enc != "float" && enc != "base64") throw ApiError(400, "encoding_format must be float or base64", "encoding_format");
    plan.base64 = enc == "base64";
    const Token eos = llama_vocab_eos(m.vocab());
    const bool last_pooling = m.config().pooling == "last";
    for (const auto& s : inputs) {
        if (s.empty()) throw ApiError(400, "input strings must not be empty", "input");
        auto tokens = m.tokenize(s, true, false);
        // Last-token pooling models (Qwen3-Embedding) are trained with EOS as the pooled token.
        if (last_pooling && eos != kNoToken && (tokens.empty() || tokens.back() != eos)) tokens.push_back(eos);
        plan.req.inputs.push_back(std::move(tokens));
    }
    return plan;
}

// ---------------------------------------------------------------------------------------------

std::string dump(const json& j) { return j.dump(-1, ' ', false, json::error_handler_t::replace); }

std::string new_id(const char* prefix) {
    thread_local std::mt19937_64 rng{std::random_device{}()};
    static constexpr char kHex[] = "0123456789abcdef";
    std::string id = prefix;
    uint64_t v = rng();
    for (int i = 0; i < 16; ++i) {
        id += kHex[v & 0xF];
        v >>= 4;
    }
    return id;
}

json error_body(const std::string& message, const std::string& type, const std::string& param) {
    return {{"error", {{"message", message}, {"type", type}, {"param", param.empty() ? json(nullptr) : json(param)}, {"code", nullptr}}}};
}

json timings_json(const Timings& t) {
    const int evaluated = t.n_prompt - t.n_cached;
    return {
        {"prompt_n", evaluated},
        {"cache_n", t.n_cached},
        {"prompt_ms", t.prompt_ms},
        {"prompt_per_second", t.prompt_ms > 0 ? evaluated * 1000.0 / t.prompt_ms : 0.0},
        {"predicted_n", t.n_generated},
        {"predicted_ms", t.gen_ms},
        {"predicted_per_second", t.n_generated > 1 && t.gen_ms > 0 ? (t.n_generated - 1) * 1000.0 / t.gen_ms : 0.0},
        {"queue_ms", t.queue_ms},
        {"ttft_ms", t.ttft_ms},
        {"total_ms", t.total_ms},
        {"truncated", t.truncated},
        {"shrunk", t.shrunk},
        {"http_pre_ms", t.http_pre_ms},
        {"http_first_write_ms", t.http_first_write_ms},
    };
}

namespace {

json usage_json(const Timings& t) {
    return {{"prompt_tokens", t.n_prompt},
            {"completion_tokens", t.n_generated},
            {"total_tokens", t.n_prompt + t.n_generated},
            {"prompt_tokens_details", {{"cached_tokens", t.n_cached}}}};
}

json infill_final(const GenPlan& plan, const std::string& content, const Event& done) {
    const auto& t = done.timings;
    return {{"content", content},
            {"stop", true},
            {"stop_type", done.stop_type},
            {"model", plan.model_id},
            {"tokens_predicted", t.n_generated},
            {"tokens_evaluated", t.n_prompt},
            {"tokens_cached", t.n_cached},
            {"truncated", t.truncated || t.shrunk},
            {"timings", timings_json(t)}};
}

}  // namespace

json full_response(const GenPlan& plan, const std::string& id, int64_t created, const std::string& text, const Event& done) {
    switch (plan.format) {
        case Format::Infill: return infill_final(plan, text, done);
        case Format::Completion:
            return {{"id", id},
                    {"object", "text_completion"},
                    {"created", created},
                    {"model", plan.model_id},
                    {"choices", json::array({{{"index", 0}, {"text", text}, {"finish_reason", done.finish_reason}, {"logprobs", nullptr}}})},
                    {"usage", usage_json(done.timings)},
                    {"timings", timings_json(done.timings)}};
        case Format::Chat:
            return {{"id", id},
                    {"object", "chat.completion"},
                    {"created", created},
                    {"model", plan.model_id},
                    {"choices", json::array({{{"index", 0},
                                              {"message", {{"role", "assistant"}, {"content", text}}},
                                              {"finish_reason", done.finish_reason},
                                              {"logprobs", nullptr}}})},
                    {"usage", usage_json(done.timings)},
                    {"timings", timings_json(done.timings)}};
    }
    return {};
}

std::vector<std::string> stream_text(const GenPlan& plan, const std::string& id, int64_t created, const std::string& text,
                                     bool first) {
    std::vector<std::string> out;
    switch (plan.format) {
        case Format::Infill:
            out.push_back(dump({{"content", text}, {"stop", false}}));
            break;
        case Format::Completion:
            out.push_back(dump({{"id", id},
                                {"object", "text_completion"},
                                {"created", created},
                                {"model", plan.model_id},
                                {"choices", json::array({{{"index", 0}, {"text", text}, {"finish_reason", nullptr}, {"logprobs", nullptr}}})}}));
            break;
        case Format::Chat: {
            auto chunk = [&](json delta) {
                return dump({{"id", id},
                             {"object", "chat.completion.chunk"},
                             {"created", created},
                             {"model", plan.model_id},
                             {"choices", json::array({{{"index", 0}, {"delta", std::move(delta)}, {"finish_reason", nullptr}, {"logprobs", nullptr}}})}});
            };
            if (first) out.push_back(chunk({{"role", "assistant"}, {"content", ""}}));
            if (!text.empty()) out.push_back(chunk({{"content", text}}));
            break;
        }
    }
    return out;
}

std::vector<std::string> stream_done(const GenPlan& plan, const std::string& id, int64_t created, const Event& done) {
    std::vector<std::string> out;
    switch (plan.format) {
        case Format::Infill:
            out.push_back(dump(infill_final(plan, "", done)));
            return out;
        case Format::Completion:
            out.push_back(dump({{"id", id},
                                {"object", "text_completion"},
                                {"created", created},
                                {"model", plan.model_id},
                                {"choices", json::array({{{"index", 0}, {"text", ""}, {"finish_reason", done.finish_reason}, {"logprobs", nullptr}}})},
                                {"timings", timings_json(done.timings)}}));
            break;
        case Format::Chat:
            out.push_back(dump({{"id", id},
                                {"object", "chat.completion.chunk"},
                                {"created", created},
                                {"model", plan.model_id},
                                {"choices", json::array({{{"index", 0}, {"delta", json::object()}, {"finish_reason", done.finish_reason}, {"logprobs", nullptr}}})},
                                {"timings", timings_json(done.timings)}}));
            break;
    }
    if (plan.include_usage) {
        out.push_back(dump({{"id", id},
                            {"object", plan.format == Format::Chat ? "chat.completion.chunk" : "text_completion"},
                            {"created", created},
                            {"model", plan.model_id},
                            {"choices", json::array()},
                            {"usage", usage_json(done.timings)}}));
    }
    out.emplace_back("[DONE]");
    return out;
}

namespace {

std::string base64_floats(const std::vector<float>& v) {
    static constexpr char kAlphabet[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string bytes(v.size() * sizeof(float), '\0');
    std::memcpy(bytes.data(), v.data(), bytes.size());  // little-endian float32, as OpenAI returns
    std::string out;
    out.reserve((bytes.size() + 2) / 3 * 4);
    size_t i = 0;
    for (; i + 2 < bytes.size(); i += 3) {
        const uint32_t n = (static_cast<uint8_t>(bytes[i]) << 16) | (static_cast<uint8_t>(bytes[i + 1]) << 8) |
                           static_cast<uint8_t>(bytes[i + 2]);
        out += kAlphabet[(n >> 18) & 63];
        out += kAlphabet[(n >> 12) & 63];
        out += kAlphabet[(n >> 6) & 63];
        out += kAlphabet[n & 63];
    }
    const size_t rest = bytes.size() - i;
    if (rest > 0) {
        uint32_t n = static_cast<uint32_t>(static_cast<uint8_t>(bytes[i])) << 16;
        if (rest == 2) n |= static_cast<uint32_t>(static_cast<uint8_t>(bytes[i + 1])) << 8;
        out += kAlphabet[(n >> 18) & 63];
        out += kAlphabet[(n >> 12) & 63];
        out += rest == 2 ? kAlphabet[(n >> 6) & 63] : '=';
        out += '=';
    }
    return out;
}

}  // namespace

json embeddings_response(const EmbedPlan& plan, const Event& done) {
    json data = json::array();
    for (size_t i = 0; i < done.embeddings.size(); ++i) {
        json item = {{"object", "embedding"}, {"index", i}};
        if (plan.base64) item["embedding"] = base64_floats(done.embeddings[i]);
        else item["embedding"] = done.embeddings[i];
        data.push_back(std::move(item));
    }
    return {{"object", "list"},
            {"data", std::move(data)},
            {"model", plan.model_id},
            {"usage", {{"prompt_tokens", done.timings.n_prompt}, {"total_tokens", done.timings.n_prompt}}}};
}

json models_response(const std::vector<ModelStatus>& models) {
    json data = json::array();
    for (const auto& m : models) {
        data.push_back({{"id", m.id},
                        {"object", "model"},
                        {"created", 0},
                        {"owned_by", "opca"},
                        {"roles", m.roles},
                        {"meta", {{"description", m.description},
                                  {"size_bytes", m.size_bytes},
                                  {"n_params", m.n_params},
                                  {"n_ctx_slot", m.n_ctx_slot},
                                  {"slots", m.slots_total},
                                  {"embedding", m.embedding}}}});
    }
    return {{"object", "list"}, {"data", std::move(data)}};
}

}  // namespace opca::inferd::protocol
