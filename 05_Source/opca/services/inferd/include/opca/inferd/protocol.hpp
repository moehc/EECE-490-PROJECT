#pragma once
// HTTP request/response bodies: OpenAI-compatible /v1/completions, /v1/chat/completions,
// /v1/embeddings, /v1/models, and llama.cpp-compatible /infill (used by llama.vscode).
// Parsing turns a JSON body into an engine request (tokenized here, on the HTTP worker thread);
// formatting turns engine events into response bodies. No HTTP library types in this interface.

#include "opca/inferd/engine.hpp"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace opca::inferd::protocol {

using json = nlohmann::json;

struct ApiError : std::runtime_error {
    ApiError(int http_status, const std::string& message, std::string bad_param = {},
             std::string error_type = "invalid_request_error")
        : std::runtime_error(message), status(http_status), param(std::move(bad_param)), type(std::move(error_type)) {}
    int status;
    std::string param;
    std::string type;
};

enum class Format { Completion, Chat, Infill };

// Who is calling, as established by authentication.
struct Caller {
    std::string client = "anonymous";
    std::string scope = "default";
    bool background = false;   // X-OPCA-Priority: background
    std::string chat_role = "chat";  // X-OPCA-Role: chat | review
};

struct GenPlan {
    Format format = Format::Completion;
    GenRequest req;
    bool stream = false;
    bool include_usage = false;
    std::string model_id;
};

struct EmbedPlan {
    EmbedRequest req;
    std::string model_id;
    bool base64 = false;
};

// Request parsing. Throws ApiError.
GenPlan parse_completions(const json& body, const Engine& engine, const Caller& caller);  // FIM when "suffix" is set
GenPlan parse_infill(const json& body, const Engine& engine, const Caller& caller);
// llama-server's /completion: a raw prompt (a client-templated FIM prompt is recognised and served
// as FIM), answered in the /infill shape.
GenPlan parse_completion_native(const json& body, const Engine& engine, const Caller& caller);
GenPlan parse_chat(const json& body, const Engine& engine, const Caller& caller);
EmbedPlan parse_embeddings(const json& body, const Engine& engine, const Caller& caller);

// Response formatting.
json error_body(const std::string& message, const std::string& type, const std::string& param = {});
json full_response(const GenPlan& plan, const std::string& id, int64_t created, const std::string& text, const Event& done);
// SSE payloads (without the "data: " framing) for a piece of streamed text.
std::vector<std::string> stream_text(const GenPlan& plan, const std::string& id, int64_t created, const std::string& text,
                                     bool first);
// SSE payloads that end a stream, including "[DONE]" for the OpenAI formats.
std::vector<std::string> stream_done(const GenPlan& plan, const std::string& id, int64_t created, const Event& done);
json embeddings_response(const EmbedPlan& plan, const Event& done);
json models_response(const std::vector<ModelStatus>& models);
json timings_json(const Timings& t);

// JSON serialisation that never throws on invalid UTF-8 (the model can emit any bytes).
std::string dump(const json& j);
// "cmpl-…" / "chatcmpl-…" style identifiers.
std::string new_id(const char* prefix);

}  // namespace opca::inferd::protocol
