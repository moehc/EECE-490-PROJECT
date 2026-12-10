#pragma once
// Work items handed to the engine and the events it sends back.

#include "opca/inferd/fim.hpp"
#include "opca/inferd/stop.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace opca::inferd {

// Lower value = served first.
enum class Priority : int {
    Interactive = 0,  // inline completion (FIM): a developer is waiting with the cursor still
    Embed = 1,        // embeddings for retrieval, needed before a completion or chat can start
    Chat = 2,         // chat; a person reads the stream
    Background = 3,   // review jobs, batch work, cache warm-up requests
};
const char* priority_name(Priority p);

struct SamplingParams {
    float temperature = 0.8f;
    int top_k = 40;
    float top_p = 0.95f;
    float min_p = 0.05f;
    float repeat_penalty = 1.0f;
    int repeat_last_n = 64;
    float presence_penalty = 0.0f;
    float frequency_penalty = 0.0f;
    uint32_t seed = 0xFFFFFFFF;          // LLAMA_DEFAULT_SEED: random
    std::vector<std::string> samplers;   // explicit order (penalties, top_k, top_p, min_p, temperature, infill)
    std::string grammar;                 // GBNF; empty = unconstrained
    bool ignore_eos = false;
};

struct GenRequest {
    std::string role;                    // fim | completion | chat | review
    Priority priority = Priority::Chat;
    std::string scope;                   // KV-cache isolation key: requests only reuse cache from the same scope
    std::string client;                  // client name for logs and metrics (never code)
    std::vector<Token> prompt;
    std::optional<FimPrompt> fim;        // FIM requests: section layout, used to shrink the prompt for a cold slot
    int n_predict = 64;                  // 0: evaluate the prompt only (cache warm-up)
    SamplingParams sampling;
    StopRules stop;
};

struct EmbedRequest {
    std::vector<std::vector<Token>> inputs;
    Priority priority = Priority::Embed; // Background for bulk indexing
    int dimensions = 0;                  // >0: keep the first N dimensions (Matryoshka) and re-normalise
    std::string scope;
    std::string client;
};

struct Timings {
    int n_prompt = 0;      // prompt tokens
    int n_cached = 0;      // of which reused from the KV cache
    int n_generated = 0;
    double queue_ms = 0;   // submit -> slot assigned
    double prompt_ms = 0;  // slot assigned -> first token sampled
    double ttft_ms = 0;    // submit -> first token sampled
    double gen_ms = 0;     // first token -> last token
    double total_ms = 0;   // submit -> done
    // Set by the HTTP layer, measured from the moment the request handler started:
    double http_pre_ms = 0;          // -> request queued (JSON parsing, tokenization, prompt layout)
    double http_first_write_ms = 0;  // -> first streamed event handed to the socket (streams only)
    bool truncated = false;  // the prompt was cut to the configured section limits or the context
    bool shrunk = false;     // cold slot: the prompt was cut to what cold_prefill_budget_ms covers
};

struct Event {
    enum class Kind { Text, Done, Error };
    Kind kind = Kind::Text;
    std::string text;            // Text: newly released output (the first Text event may be empty: first token)
    std::string finish_reason;   // Done: "stop" | "length"
    std::string stop_type;       // Done: "eos" | "word" | "indent" | "time" | "limit" | "context" | "none"
    Timings timings;             // Done
    std::vector<std::vector<float>> embeddings;  // Done (embedding requests)
    int status = 500;            // Error: HTTP status to report
    std::string error;           // Error: message
};

// One request's event stream. The engine pushes, an HTTP worker pops. Cancelling it (client gone)
// makes the engine drop the request at its next step.
class Channel {
public:
    void push(Event e);
    // Waits up to `timeout`; nullopt if nothing arrived.
    std::optional<Event> pop(std::chrono::milliseconds timeout);
    void cancel() { cancelled_.store(true); }
    bool cancelled() const { return cancelled_.load(); }

private:
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<Event> events_;
    std::atomic<bool> cancelled_{false};
};

// Thrown by Engine::submit for requests that cannot be queued.
struct EngineError : std::runtime_error {
    EngineError(int http_status, const std::string& message) : std::runtime_error(message), status(http_status) {}
    int status;
};

}  // namespace opca::inferd
