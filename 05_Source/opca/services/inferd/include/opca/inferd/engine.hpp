#pragma once
// The inference engine: owns every model on the device and one scheduler thread that drives them.
//
// One thread for the whole device is deliberate. The GPU runs one model step at a time, so the
// order of steps is the scheduling policy:
//   - each model runs continuous batching: every busy slot contributes its next token (decode) and
//     prompts are evaluated in chunks inside the same llama_process call;
//   - inline-completion work goes first. While completions are active, chat prefill is cut into
//     small chunks (prefill_chunk_ms_interactive) and a separate chat model steps at most every
//     chat_max_stall_ms, so a completion never waits behind a long chat step;
//   - slots keep their KV cache after a request; a new request takes the idle slot that shares the
//     longest prefix with it, within the same cache scope only;
//   - a FIM request on a cold slot is shrunk to what cold_prefill_budget_ms of prefill covers; the
//     full prompt is then evaluated in the background so the next keystroke finds it cached.

#include "opca/common/metrics.hpp"
#include "opca/inferd/config.hpp"
#include "opca/inferd/model.hpp"
#include "opca/inferd/request.hpp"

#include <atomic>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace opca::inferd {

struct ModelStatus {
    std::string id;
    std::vector<std::string> roles;
    std::string description;
    uint64_t size_bytes = 0;
    uint64_t n_params = 0;
    int n_ctx_slot = 0;
    int slots_total = 0;
    int slots_busy = 0;
    int queued = 0;
    double prefill_tokens_per_s = 0;  // marginal prompt tokens per second; 0 until measured
    bool embedding = false;
};

class Engine {
public:
    Engine(Config cfg, metrics::Registry& metrics);
    ~Engine();
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    // Verifies checksums and loads every configured model. Throws std::runtime_error.
    void load();
    void start();
    void stop();
    bool ready() const { return ready_.load(); }

    // Queue a generation / embedding request. Throws EngineError (4xx/5xx) when it cannot be queued.
    std::shared_ptr<Channel> submit(GenRequest req);
    std::shared_ptr<Channel> submit(EmbedRequest req);

    // Models are immutable once loaded; their tokenizers may be used from any thread.
    const Model* model_for_role(const std::string& role) const;
    const Model* model_by_id(const std::string& id) const;
    std::vector<ModelStatus> status() const;
    const Config& config() const { return cfg_; }

    // Internal types, defined in engine.cpp.
    struct ModelState;
    struct Task;
    struct Slot;

private:
    using TimePoint = std::chrono::steady_clock::time_point;

    void run();
    bool step_any();  // one scheduling round; false when nothing ran
    bool step_model(ModelState& ms, bool interactive_recent);
    bool step_embed(ModelState& ms, Priority which, size_t token_cap);
    void reap_cancelled(ModelState& ms);
    void assign_slots(ModelState& ms, TimePoint now);
    void start_task(ModelState& ms, Slot& s, const std::shared_ptr<Task>& task, size_t n_keep, TimePoint now);
    void sample_and_emit(ModelState& ms, Slot& s, TimePoint now);
    void finish(ModelState& ms, Slot& s, const char* finish_reason, const char* stop_type, TimePoint now, bool flush);
    void fail(ModelState& ms, Slot& s, int status, const std::string& message);
    void release(ModelState& ms, Slot& s, bool warm);
    void dequeued(Task& t);
    void fail_all(int status, const std::string& message);
    size_t interactive_chunk_tokens(const ModelState& ms) const;
    size_t idle_chunk_tokens(const ModelState& ms) const;
    size_t cold_budget_tokens(const ModelState& ms) const;
    static bool has_interactive_work(const ModelState& ms);
    static bool has_work(const ModelState& ms);
    static bool has_embed_work(const ModelState& ms, Priority which);

    Config cfg_;
    metrics::Registry& metrics_;
    std::vector<std::unique_ptr<ModelState>> models_;
    std::atomic<bool> ready_{false};
    std::atomic<bool> stop_{false};
    std::atomic<int> waiting_{0};  // queued requests across all models (for the max_queue limit)
    bool serves_completions_ = false;  // some model has the fim or completion role
    std::thread thread_;

    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::vector<std::shared_ptr<Task>> incoming_;
    std::atomic<uint64_t> next_id_{1};
    int64_t tick_ = 0;
    TimePoint last_interactive_{};
};

// Verifies a file's SHA-256 against an expected hex digest (no-op when expected is empty).
// Throws std::runtime_error on mismatch.
void verify_sha256(const std::string& path, const std::string& expected, const std::string& what);

}  // namespace opca::inferd
