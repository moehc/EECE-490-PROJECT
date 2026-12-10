#include "opca/inferd/engine.hpp"

#include "opca/common/log.hpp"
#include "opca/common/sha256.hpp"
#include "opca/common/utf8.hpp"
#include "opca/inferd/prefix_cache.hpp"
#include "opca/inferd/step_cost.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <mutex>
#include <optional>

namespace opca::inferd {

using Clock = std::chrono::steady_clock;

namespace {

double ms_between(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

constexpr size_t kChunkDefault = 256;      // interactive prompt chunk until step costs are measured
constexpr size_t kIdleChunkDefault = 512;  // prompt chunk with no completion activity, until measured
constexpr size_t kChunkMin = 32;

void llama_log_bridge(ggml_log_level level, const char* text, void* /*user*/) {
    if (text == nullptr) return;
    std::string_view s(text);
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.remove_suffix(1);
    if (s.empty()) return;
    // llama.cpp logs describe model loading and hardware; it never sees request text in this process.
    switch (level) {
        case GGML_LOG_LEVEL_ERROR: OPCA_LOG_ERROR("llama", "%.*s", static_cast<int>(s.size()), s.data()); break;
        case GGML_LOG_LEVEL_WARN: OPCA_LOG_WARN("llama", "%.*s", static_cast<int>(s.size()), s.data()); break;
        default: OPCA_LOG_DEBUG("llama", "%.*s", static_cast<int>(s.size()), s.data()); break;
    }
}

void init_backend_once() {
    static std::once_flag once;
    std::call_once(once, [] {
        llama_log_set(llama_log_bridge, nullptr);
        llama_backend_init();
    });
}

}  // namespace

const char* priority_name(Priority p) {
    switch (p) {
        case Priority::Interactive: return "interactive";
        case Priority::Embed: return "embed";
        case Priority::Chat: return "chat";
        case Priority::Background: return "background";
    }
    return "unknown";
}

void Channel::push(Event e) {
    {
        std::lock_guard<std::mutex> lk(mu_);
        events_.push_back(std::move(e));
    }
    cv_.notify_one();
}

std::optional<Event> Channel::pop(std::chrono::milliseconds timeout) {
    std::unique_lock<std::mutex> lk(mu_);
    if (!cv_.wait_for(lk, timeout, [&] { return !events_.empty(); })) return std::nullopt;
    Event e = std::move(events_.front());
    events_.pop_front();
    return e;
}

void verify_sha256(const std::string& path, const std::string& expected, const std::string& what) {
    if (expected.empty()) {
        OPCA_LOG_WARN("engine", "%s: no sha256 configured, %s is not verified", what.c_str(), path.c_str());
        return;
    }
    const auto start = Clock::now();
    const std::string actual = sha256_file(path);
    if (!digest_equal(actual, expected)) {
        throw std::runtime_error(what + ": SHA-256 mismatch for " + path + " (expected " + expected + ", got " + actual +
                                 ")");
    }
    OPCA_LOG_INFO("engine", "%s: SHA-256 verified in %.1f s", what.c_str(), ms_between(start, Clock::now()) / 1000.0);
}

// ---------------------------------------------------------------------------------------------
// Internal state

struct Engine::Task {
    uint64_t id = 0;
    bool embed = false;
    GenRequest gen;
    EmbedRequest emb;
    std::shared_ptr<Channel> ch = std::make_shared<Channel>();
    Clock::time_point t_submit;
    ModelState* target = nullptr;
    bool waiting = true;  // counted in Engine::waiting_
    std::string kind;     // metrics label
    // embeddings
    size_t next_input = 0;
    size_t done_inputs = 0;
    std::vector<std::vector<float>> results;
    Clock::time_point t_started{};
};

struct Engine::Slot {
    enum class State { Idle, Prefill, Generate, Warm };
    int id = 0;
    State state = State::Idle;
    std::shared_ptr<Task> task;
    std::string scope;
    std::vector<Token> cache;   // tokens whose KV entries sit in this sequence, positions 0..size-1
    std::vector<Token> prompt;  // prompt being evaluated (possibly shrunk)
    size_t n_past = 0;          // prompt tokens already in the KV cache
    size_t n_in_batch = 0;      // tokens this slot put into the current step
    int32_t out_idx = -1;       // batch index of this slot's output in the current step
    Token pending = -1;         // sampled token that still has to be fed to the model
    llama_sampler* smpl = nullptr;
    std::optional<StopController> stop;
    std::string utf8_tail;      // trailing bytes of an incomplete UTF-8 sequence
    int n_generated = 0;
    int64_t last_used = 0;
    Clock::time_point t_assigned{}, t_first{};
    Timings timings;
    std::vector<Token> warm;       // State::Warm: full prompt being evaluated in the background
    std::vector<Token> warm_next;  // full prompt of a shrunk request, warmed once the request ends

    bool busy() const { return state == State::Prefill || state == State::Generate; }
};

struct Engine::ModelState {
    std::unique_ptr<Model> model;
    std::vector<Slot> slots;
    llama_batch_ext* batch = nullptr;
    std::vector<std::shared_ptr<Task>> queue;
    StepCost cost;  // measured cost of a step, to turn time budgets into token counts
    Clock::time_point last_step{};
    bool interactive_role = false;
    std::vector<llama_logit_bias> eog_bias;

    metrics::Gauge* g_busy = nullptr;
    metrics::Gauge* g_queue = nullptr;
    metrics::Gauge* g_rate = nullptr;
    metrics::Histogram* h_step = nullptr;
    metrics::Counter* c_prompt = nullptr;
    metrics::Counter* c_cached = nullptr;
    metrics::Counter* c_generated = nullptr;
    metrics::Counter* c_shrunk = nullptr;
    metrics::Counter* c_warmed = nullptr;

    ~ModelState() {
        for (auto& s : slots) {
            if (s.smpl) llama_sampler_free(s.smpl);
        }
        if (batch) llama_batch_ext_free(batch);
    }
};

// ---------------------------------------------------------------------------------------------
// Lifecycle

Engine::Engine(Config cfg, metrics::Registry& metrics) : cfg_(std::move(cfg)), metrics_(metrics) {
    init_backend_once();
}

Engine::~Engine() {
    stop();
    models_.clear();
}

void Engine::load() {
    for (const auto& mc : cfg_.models) {
        verify_sha256(mc.path, mc.sha256, "model " + mc.id);
        for (const auto& l : mc.lora) verify_sha256(l.path, l.sha256, "LoRA adapter for " + mc.id);

        auto ms = std::make_unique<ModelState>();
        ms->model = std::make_unique<Model>(mc);
        ms->batch = llama_batch_ext_init(ms->model->ctx());
        if (!ms->batch) throw std::runtime_error("failed to allocate a batch for model " + mc.id);
        ms->slots.resize(static_cast<size_t>(mc.slots));
        for (size_t i = 0; i < ms->slots.size(); ++i) ms->slots[i].id = static_cast<int>(i);
        ms->interactive_role = ms->model->has_role("fim") || ms->model->has_role("completion");
        serves_completions_ = serves_completions_ || ms->interactive_role;
        const int32_t n_vocab = llama_vocab_n_tokens(ms->model->vocab());
        for (Token t = 0; t < n_vocab; ++t) {
            if (ms->model->is_eog(t)) ms->eog_bias.push_back({t, -std::numeric_limits<float>::infinity()});
        }

        const metrics::Labels l = {{"model", mc.id}};
        ms->g_busy = &metrics_.gauge("opca_inferd_slots_busy", "Slots processing a request", l);
        ms->g_queue = &metrics_.gauge("opca_inferd_queue_depth", "Requests waiting for a slot", l);
        ms->g_rate = &metrics_.gauge("opca_inferd_prefill_tokens_per_second", "Measured prompt evaluation rate", l);
        ms->h_step = &metrics_.histogram("opca_inferd_step_seconds", "Duration of one llama_process call",
                                         metrics::Registry::latency_buckets_seconds(), l);
        ms->c_prompt = &metrics_.counter("opca_inferd_prompt_tokens_total", "Prompt tokens received", l);
        ms->c_cached = &metrics_.counter("opca_inferd_cached_tokens_total", "Prompt tokens reused from the KV cache", l);
        ms->c_generated = &metrics_.counter("opca_inferd_generated_tokens_total", "Tokens generated", l);
        ms->c_shrunk = &metrics_.counter("opca_inferd_fim_shrunk_total", "FIM prompts shrunk for a cold slot", l);
        ms->c_warmed = &metrics_.counter("opca_inferd_fim_warmed_total", "Shrunk FIM prompts evaluated in full in the background", l);
        metrics_.gauge("opca_inferd_slots_total", "Configured slots", l).set(mc.slots);
        metrics_.gauge("opca_inferd_model_loaded", "1 when the model is loaded", l).set(1);
        models_.push_back(std::move(ms));
    }
    ready_.store(true);
}

void Engine::start() {
    if (thread_.joinable()) return;
    stop_.store(false);
    thread_ = std::thread([this] { run(); });
}

void Engine::stop() {
    if (!thread_.joinable()) return;
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_.store(true);
    }
    cv_.notify_all();
    thread_.join();
    fail_all(503, "the server is shutting down");
}

void Engine::fail_all(int status, const std::string& message) {
    std::vector<std::shared_ptr<Task>> incoming;
    {
        std::lock_guard<std::mutex> lk(mu_);
        incoming.swap(incoming_);
    }
    auto error = [&](Task& t) {
        Event e;
        e.kind = Event::Kind::Error;
        e.status = status;
        e.error = message;
        t.ch->push(std::move(e));
        dequeued(t);
    };
    for (auto& t : incoming) error(*t);
    for (auto& ms : models_) {
        for (auto& t : ms->queue) error(*t);
        ms->queue.clear();
        for (auto& s : ms->slots) {
            if (s.busy()) fail(*ms, s, status, message);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Submission (HTTP worker threads)

const Model* Engine::model_for_role(const std::string& role) const {
    if (!ready_.load()) return nullptr;  // models_ is still being filled by load()
    for (const auto& ms : models_) {
        if (ms->model->has_role(role)) return ms->model.get();
    }
    return nullptr;
}

const Model* Engine::model_by_id(const std::string& id) const {
    if (!ready_.load()) return nullptr;
    for (const auto& ms : models_) {
        if (ms->model->id() == id) return ms->model.get();
    }
    return nullptr;
}

std::shared_ptr<Channel> Engine::submit(GenRequest req) {
    if (!ready_.load()) throw EngineError(503, "models are still loading");
    ModelState* target = nullptr;
    for (const auto& ms : models_) {
        if (ms->model->has_role(req.role)) target = ms.get();
    }
    if (!target || target->model->embedding()) throw EngineError(404, "no model is configured for role '" + req.role + "'");
    const auto& m = *target->model;
    if (req.prompt.empty()) throw EngineError(400, "the prompt is empty");
    if (req.n_predict < 0) throw EngineError(400, "max_tokens must not be negative");
    if (req.prompt.size() + static_cast<size_t>(req.n_predict) > static_cast<size_t>(m.n_ctx_slot())) {
        throw EngineError(400, "the prompt (" + std::to_string(req.prompt.size()) + " tokens) plus max_tokens (" +
                                   std::to_string(req.n_predict) + ") exceeds the context of " +
                                   std::to_string(m.n_ctx_slot()) + " tokens");
    }
    if (!req.sampling.grammar.empty()) {
        llama_sampler* g = llama_sampler_init_grammar(m.vocab(), req.sampling.grammar.c_str(), "root");
        if (!g) throw EngineError(400, "the grammar could not be parsed");
        llama_sampler_free(g);
    }
    auto task = std::make_shared<Task>();
    task->id = next_id_.fetch_add(1);
    task->kind = req.role;
    task->gen = std::move(req);
    task->target = target;
    task->t_submit = Clock::now();
    auto ch = task->ch;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (stop_.load()) throw EngineError(503, "the server is shutting down");
        if (waiting_.load() >= cfg_.engine.max_queue) throw EngineError(503, "too many queued requests, retry later");
        waiting_.fetch_add(1);
        incoming_.push_back(std::move(task));
    }
    cv_.notify_one();
    return ch;
}

std::shared_ptr<Channel> Engine::submit(EmbedRequest req) {
    if (!ready_.load()) throw EngineError(503, "models are still loading");
    ModelState* target = nullptr;
    for (const auto& ms : models_) {
        if (ms->model->embedding()) target = ms.get();
    }
    if (!target) throw EngineError(404, "no embedding model is configured");
    if (req.inputs.empty()) throw EngineError(400, "input is empty");
    const auto max_tokens = static_cast<size_t>(target->model->config().max_input_tokens);
    for (const auto& in : req.inputs) {
        if (in.empty()) throw EngineError(400, "an input is empty");
        if (in.size() > max_tokens) {
            throw EngineError(400, "an input has " + std::to_string(in.size()) + " tokens; the limit is " +
                                       std::to_string(max_tokens));
        }
    }
    if (req.dimensions < 0 || req.dimensions > target->model->n_embd()) {
        throw EngineError(400, "dimensions must be between 1 and " + std::to_string(target->model->n_embd()));
    }
    auto task = std::make_shared<Task>();
    task->id = next_id_.fetch_add(1);
    task->embed = true;
    task->kind = "embed";
    task->results.resize(req.inputs.size());
    task->emb = std::move(req);
    task->target = target;
    task->t_submit = Clock::now();
    auto ch = task->ch;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (stop_.load()) throw EngineError(503, "the server is shutting down");
        if (waiting_.load() >= cfg_.engine.max_queue) throw EngineError(503, "too many queued requests, retry later");
        waiting_.fetch_add(1);
        incoming_.push_back(std::move(task));
    }
    cv_.notify_one();
    return ch;
}

void Engine::dequeued(Task& t) {
    if (t.waiting) {
        t.waiting = false;
        waiting_.fetch_sub(1);
    }
}

std::vector<ModelStatus> Engine::status() const {
    // Reads gauges rather than engine-thread state, so it is safe from any thread.
    std::vector<ModelStatus> out;
    if (!ready_.load()) return out;
    for (const auto& ms : models_) {
        const auto& m = *ms->model;
        ModelStatus st;
        st.id = m.id();
        st.roles = m.config().roles;
        st.description = m.description();
        st.size_bytes = m.size_bytes();
        st.n_params = m.n_params();
        st.n_ctx_slot = m.n_ctx_slot();
        st.slots_total = m.n_slots();
        st.slots_busy = static_cast<int>(ms->g_busy->value());
        st.queued = static_cast<int>(ms->g_queue->value());
        st.prefill_tokens_per_s = ms->g_rate->value();
        st.embedding = m.embedding();
        out.push_back(std::move(st));
    }
    return out;
}

// ---------------------------------------------------------------------------------------------
// Scheduler thread

void Engine::run() {
    while (!stop_.load()) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (auto& t : incoming_) t->target->queue.push_back(std::move(t));
            incoming_.clear();
        }
        if (!step_any()) {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait_for(lk, std::chrono::milliseconds(cfg_.engine.idle_wait_ms),
                         [&] { return stop_.load() || !incoming_.empty(); });
        }
    }
}

bool Engine::has_interactive_work(const ModelState& ms) {
    for (const auto& s : ms.slots) {
        if (s.busy() && s.task->gen.priority == Priority::Interactive) return true;
    }
    for (const auto& t : ms.queue) {
        if (!t->embed && t->gen.priority == Priority::Interactive) return true;
    }
    return false;
}

bool Engine::has_embed_work(const ModelState& ms, Priority which) {
    return std::any_of(ms.queue.begin(), ms.queue.end(),
                       [which](const std::shared_ptr<Task>& t) { return t->embed && t->emb.priority == which; });
}

bool Engine::has_work(const ModelState& ms) {
    if (!ms.queue.empty()) return true;
    return std::any_of(ms.slots.begin(), ms.slots.end(),
                       [](const Slot& s) { return s.busy() || s.state == Slot::State::Warm; });
}

size_t Engine::interactive_chunk_tokens(const ModelState& ms) const {
    const auto n_batch = static_cast<size_t>(ms.model->n_batch());
    const size_t n = ms.cost.tokens_within(cfg_.engine.prefill_chunk_ms_interactive, kChunkDefault);
    return std::clamp(n, kChunkMin, n_batch);
}

size_t Engine::idle_chunk_tokens(const ModelState& ms) const {
    const auto n_batch = static_cast<size_t>(ms.model->n_batch());
    // Without completions on this device there is nobody to keep waiting: use whole batches.
    if (!serves_completions_ || cfg_.engine.max_prefill_chunk_ms == 0) return n_batch;
    const size_t n = ms.cost.tokens_within(cfg_.engine.max_prefill_chunk_ms, kIdleChunkDefault);
    return std::clamp(n, kChunkMin, n_batch);
}

size_t Engine::cold_budget_tokens(const ModelState& ms) const {
    if (cfg_.fim.cold_prefill_budget_ms == 0) return std::numeric_limits<size_t>::max();
    const size_t n = ms.cost.tokens_within(cfg_.fim.cold_prefill_budget_ms,
                                           static_cast<size_t>(cfg_.fim.cold_prompt_tokens_default));
    return std::max(n, 2 * kChunkMin);
}

bool Engine::step_any() {
    const auto now = Clock::now();
    for (auto& ms : models_) {
        reap_cancelled(*ms);
        if (!ms->model->embedding()) assign_slots(*ms, now);
    }

    bool interactive = false;
    for (const auto& ms : models_) interactive = interactive || has_interactive_work(*ms);
    if (interactive) last_interactive_ = now;
    const bool interactive_recent =
        interactive || (last_interactive_ != TimePoint{} &&
                        ms_between(last_interactive_, now) < cfg_.engine.interactive_window_ms);

    bool did = false;
    bool ran_interactive = false;
    // 1. Models with inline-completion work.
    for (auto& ms : models_) {
        if (!ms->model->embedding() && has_interactive_work(*ms)) {
            did = step_model(*ms, interactive_recent) || did;
            ran_interactive = true;
        }
    }
    // 2. Embeddings someone is waiting for (retrieval for a completion or a chat).
    for (auto& ms : models_) {
        if (ms->model->embedding() && has_embed_work(*ms, Priority::Embed)) {
            did = step_embed(*ms, Priority::Embed, static_cast<size_t>(ms->model->n_batch())) || did;
        }
    }
    // 3. Everything else: chat, background work, cache warm-up, bulk indexing. Behind completions,
    //    each model steps at most every chat_max_stall_ms, in small chunks.
    for (auto& ms : models_) {
        const bool embedding = ms->model->embedding();
        if (embedding ? !has_embed_work(*ms, Priority::Background) : (has_interactive_work(*ms) || !has_work(*ms))) {
            continue;
        }
        if (ran_interactive && ms->last_step != TimePoint{} &&
            ms_between(ms->last_step, Clock::now()) < cfg_.engine.chat_max_stall_ms) {
            continue;
        }
        if (embedding) {
            const size_t cap = interactive_recent ? interactive_chunk_tokens(*ms) : idle_chunk_tokens(*ms);
            did = step_embed(*ms, Priority::Background, cap) || did;
        } else {
            did = step_model(*ms, interactive_recent) || did;
        }
    }

    for (auto& ms : models_) {
        const auto busy = std::count_if(ms->slots.begin(), ms->slots.end(), [](const Slot& s) { return s.busy(); });
        ms->g_busy->set(static_cast<double>(busy));
        ms->g_queue->set(static_cast<double>(ms->queue.size()));
        const double per_token = ms->cost.per_token_ms();
        ms->g_rate->set(per_token > 0 ? 1000.0 / per_token : 0.0);
    }
    return did;
}

void Engine::reap_cancelled(ModelState& ms) {
    auto& q = ms.queue;
    q.erase(std::remove_if(q.begin(), q.end(),
                           [&](const std::shared_ptr<Task>& t) {
                               if (!t->ch->cancelled()) return false;
                               dequeued(*t);
                               metrics_
                                   .counter("opca_inferd_requests_total", "Requests by outcome",
                                            {{"model", ms.model->id()}, {"kind", t->kind}, {"outcome", "cancelled"}})
                                   .inc();
                               return true;
                           }),
            q.end());
    for (auto& s : ms.slots) {
        if (s.busy() && s.task->ch->cancelled()) {
            metrics_
                .counter("opca_inferd_requests_total", "Requests by outcome",
                         {{"model", ms.model->id()}, {"kind", s.task->kind}, {"outcome", "cancelled"}})
                .inc();
            release(ms, s, true);
        }
    }
}

void Engine::assign_slots(ModelState& ms, TimePoint now) {
    if (ms.queue.empty()) return;
    std::stable_sort(ms.queue.begin(), ms.queue.end(), [](const auto& a, const auto& b) {
        if (a->gen.priority != b->gen.priority) return a->gen.priority < b->gen.priority;
        return a->id < b->id;
    });
    // A model that serves completions keeps one slot free of chat/background work, so a keystroke
    // never waits for a chat to finish.
    const bool reserve = ms.interactive_role && ms.slots.size() > 1;
    size_t busy_other = 0;
    for (const auto& s : ms.slots) {
        if (s.busy() && s.task->gen.priority != Priority::Interactive) ++busy_other;
    }
    std::vector<SlotView> views(ms.slots.size());
    for (size_t i = 0; i < ms.slots.size(); ++i) {
        const auto& s = ms.slots[i];
        views[i].busy = s.busy();
        views[i].last_used = s.last_used;
        if (!views[i].busy) {
            views[i].scope = s.scope;
            views[i].cache = s.cache;
        }
    }
    std::vector<std::shared_ptr<Task>> remaining;
    for (auto& task : ms.queue) {
        const bool interactive = task->gen.priority == Priority::Interactive;
        if (reserve && !interactive && busy_other + 1 >= ms.slots.size()) {
            remaining.push_back(task);
            continue;
        }
        const SlotChoice choice = choose_slot(views, task->gen.scope, task->gen.prompt);
        if (choice.slot < 0) {
            remaining.push_back(task);
            continue;
        }
        const auto i = static_cast<size_t>(choice.slot);
        start_task(ms, ms.slots[i], task, choice.n_keep, now);
        views[i].busy = true;
        views[i].cache.clear();
        if (!interactive) ++busy_other;
    }
    ms.queue.swap(remaining);
}

void Engine::start_task(ModelState& ms, Slot& s, const std::shared_ptr<Task>& task, size_t n_keep, TimePoint now) {
    dequeued(*task);
    const auto& m = *ms.model;
    auto* mem = llama_get_memory(m.ctx());
    const GenRequest& req = task->gen;

    if (s.state == Slot::State::Warm) {
        s.state = Slot::State::Idle;
        s.warm.clear();
    }
    if (s.scope != req.scope) {  // never reuse another scope's cache
        llama_memory_seq_rm(mem, s.id, -1, -1);
        s.cache.clear();
        s.scope = req.scope;
        n_keep = 0;
    }

    std::vector<Token> prompt = req.prompt;
    size_t n_past = n_keep;
    if (cfg_.engine.cache_reuse_min_chunk > 0 && n_keep < s.cache.size() && llama_memory_can_shift(mem)) {
        const ReusePlan plan =
            plan_cache_reuse(s.cache, prompt, n_keep, static_cast<size_t>(cfg_.engine.cache_reuse_min_chunk));
        for (const auto& mv : plan.moves) {
            llama_memory_seq_rm(mem, s.id, static_cast<llama_pos>(mv.to), static_cast<llama_pos>(mv.from));
            llama_memory_seq_add(mem, s.id, static_cast<llama_pos>(mv.from), static_cast<llama_pos>(mv.from + mv.n),
                                 static_cast<llama_pos>(mv.to) - static_cast<llama_pos>(mv.from));
        }
        n_past = plan.n_past;
    }
    if (!llama_memory_seq_rm(mem, s.id, static_cast<llama_pos>(n_past), -1)) {
        llama_memory_seq_rm(mem, s.id, -1, -1);
        n_past = 0;
    }
    s.cache.assign(prompt.begin(), prompt.begin() + static_cast<std::ptrdiff_t>(n_past));

    s.timings = {};
    s.warm_next.clear();
    if (req.fim) {
        s.timings.truncated = req.fim->truncated;
        const size_t budget = cold_budget_tokens(ms);
        if (prompt.size() - n_past > budget) {
            std::vector<Token> shrunk = shrink_fim_prompt(*req.fim, n_past, budget);
            const size_t keep = std::min(common_prefix(s.cache, shrunk), shrunk.size() - 1);
            if (keep < n_past) {
                llama_memory_seq_rm(mem, s.id, static_cast<llama_pos>(keep), -1);
                s.cache.resize(keep);
            }
            n_past = keep;
            prompt = std::move(shrunk);
            s.timings.shrunk = true;
            s.warm_next = req.fim->tokens;
            ms.c_shrunk->inc();
        }
    }

    // Sampler chain.
    const auto& sp = req.sampling;
    llama_sampler* chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
    const int32_t n_vocab = llama_vocab_n_tokens(m.vocab());
    if (!sp.grammar.empty()) {
        llama_sampler_chain_add(chain, llama_sampler_init_grammar(m.vocab(), sp.grammar.c_str(), "root"));
    }
    if (sp.ignore_eos && !ms.eog_bias.empty()) {
        llama_sampler_chain_add(chain, llama_sampler_init_logit_bias(n_vocab, static_cast<int32_t>(ms.eog_bias.size()),
                                                                     ms.eog_bias.data()));
    }
    static const std::vector<std::string> kDefaultOrder = {"penalties", "top_k", "top_p", "min_p", "temperature"};
    for (const auto& name : sp.samplers.empty() ? kDefaultOrder : sp.samplers) {
        if (name == "penalties") {
            if (sp.repeat_penalty != 1.0f || sp.frequency_penalty != 0.0f || sp.presence_penalty != 0.0f) {
                llama_sampler_chain_add(chain, llama_sampler_init_penalties(n_vocab, sp.repeat_last_n, sp.repeat_penalty,
                                                                            sp.frequency_penalty, sp.presence_penalty));
            }
        } else if (name == "top_k") {
            if (sp.top_k > 0) llama_sampler_chain_add(chain, llama_sampler_init_top_k(sp.top_k));
        } else if (name == "top_p") {
            if (sp.top_p < 1.0f) llama_sampler_chain_add(chain, llama_sampler_init_top_p(sp.top_p, 1));
        } else if (name == "min_p") {
            if (sp.min_p > 0.0f) llama_sampler_chain_add(chain, llama_sampler_init_min_p(sp.min_p, 1));
        } else if (name == "temperature") {
            if (sp.temperature > 0.0f) llama_sampler_chain_add(chain, llama_sampler_init_temp(sp.temperature));
        } else if (name == "infill") {
            llama_sampler_chain_add(chain, llama_sampler_init_infill(m.vocab()));
        }
    }
    llama_sampler_chain_add(chain, sp.temperature > 0.0f ? llama_sampler_init_dist(sp.seed) : llama_sampler_init_greedy());

    s.task = task;
    s.smpl = chain;
    s.prompt = std::move(prompt);
    s.n_past = n_past;
    s.state = Slot::State::Prefill;
    s.stop.emplace(req.stop);
    s.utf8_tail.clear();
    s.n_generated = 0;
    s.pending = -1;
    s.t_assigned = now;
    s.t_first = {};
    s.timings.n_prompt = static_cast<int>(s.prompt.size());
    s.timings.n_cached = static_cast<int>(n_past);
    s.timings.queue_ms = ms_between(task->t_submit, now);
    ms.c_prompt->inc(static_cast<double>(s.prompt.size()));
    ms.c_cached->inc(static_cast<double>(n_past));
}

bool Engine::step_model(ModelState& ms, bool interactive_recent) {
    const auto& m = *ms.model;
    llama_batch_ext_clear(ms.batch);
    const auto n_batch = static_cast<size_t>(m.n_batch());
    size_t budget = n_batch;
    size_t n_prompt_tokens = 0;

    auto add = [&](Slot& s, Token tok, size_t pos, bool output) {
        const int32_t idx = llama_batch_ext_add_token(ms.batch, s.id, tok);
        if (idx < 0) throw std::logic_error("batch overflow");  // budget accounting prevents this
        const auto p = static_cast<llama_pos>(pos);
        llama_batch_ext_set_pos(ms.batch, idx, &p);
        if (output) llama_batch_ext_set_output_logits(ms.batch, idx, true);
        return idx;
    };
    for (auto& s : ms.slots) {
        s.n_in_batch = 0;
        s.out_idx = -1;
    }

    // 1. One token for every generating slot.
    for (auto& s : ms.slots) {
        if (s.state != Slot::State::Generate || budget == 0) continue;
        s.out_idx = add(s, s.pending, s.cache.size(), true);
        s.n_in_batch = 1;
        --budget;
    }

    // 2. Prompt chunks: completions first and alone; others in small chunks while completions are active.
    std::vector<Slot*> prefill;
    for (auto& s : ms.slots) {
        if (s.state == Slot::State::Prefill) prefill.push_back(&s);
    }
    std::sort(prefill.begin(), prefill.end(), [](const Slot* a, const Slot* b) {
        if (a->task->gen.priority != b->task->gen.priority) return a->task->gen.priority < b->task->gen.priority;
        return a->task->id < b->task->id;
    });
    const bool interactive_prefill = std::any_of(prefill.begin(), prefill.end(), [](const Slot* s) {
        return s->task->gen.priority == Priority::Interactive;
    });
    // Chat and background prompts go in chunks, so a completion arriving meanwhile waits for one
    // short step: prefill_chunk_ms_interactive while completions are active, else max_prefill_chunk_ms.
    const size_t chunk_cap = interactive_recent ? interactive_chunk_tokens(ms) : idle_chunk_tokens(ms);
    for (Slot* s : prefill) {
        if (budget == 0) break;
        const bool interactive = s->task->gen.priority == Priority::Interactive;
        if (!interactive && interactive_prefill) continue;
        size_t n = std::min(budget, s->prompt.size() - s->n_past);
        if (!interactive) n = std::min(n, chunk_cap);
        for (size_t i = 0; i < n; ++i) {
            const size_t pos = s->n_past + i;
            const bool last = pos + 1 == s->prompt.size();
            const int32_t idx = add(*s, s->prompt[pos], pos, last);
            if (last) s->out_idx = idx;
        }
        s->n_in_batch = n;
        budget -= n;
        n_prompt_tokens += n;
    }

    // 3. Background warm-up of a shrunk FIM prompt, only when no prompt is waiting.
    if (n_prompt_tokens == 0 && ms.queue.empty()) {
        for (auto& s : ms.slots) {
            if (s.state != Slot::State::Warm || budget == 0) continue;
            const size_t n = std::min({budget, interactive_chunk_tokens(ms), s.warm.size() - s.cache.size()});
            for (size_t i = 0; i < n; ++i) add(s, s.warm[s.cache.size() + i], s.cache.size() + i, false);
            s.n_in_batch = n;
            budget -= n;
            n_prompt_tokens += n;
            break;  // one slot per step keeps the step short
        }
    }
    if (budget == n_batch) return false;

    const auto t0 = Clock::now();
    const int32_t ret = llama_process(m.ctx(), LLAMA_PROCESS_TYPE_DECODE, ms.batch);
    // On a GPU llama_process returns once the work is queued; wait for it so step times (and with
    // them the scheduler's token budgets and the reported time to first token) are real.
    if (ret == 0) llama_synchronize(m.ctx());
    const auto t1 = Clock::now();
    ms.last_step = t1;
    const double step_ms = ms_between(t0, t1);
    ms.h_step->observe(step_ms / 1000.0);

    if (ret != 0) {
        OPCA_LOG_ERROR("engine", "model %s: llama_process returned %d", m.id().c_str(), ret);
        auto* mem = llama_get_memory(m.ctx());
        for (auto& s : ms.slots) {
            if (s.n_in_batch == 0) continue;
            if (s.state == Slot::State::Warm) {
                s.state = Slot::State::Idle;
                s.warm.clear();
                llama_memory_seq_rm(mem, s.id, -1, -1);
                s.cache.clear();
            } else if (s.busy()) {
                fail(ms, s, ret == 1 ? 503 : 500,
                     ret == 1 ? "no KV cache space for this request; retry with a shorter prompt" : "inference failed");
            }
        }
        return true;
    }
    ms.cost.observe(static_cast<double>(n_batch - budget), step_ms);

    for (auto& s : ms.slots) {
        if (s.n_in_batch == 0) continue;
        switch (s.state) {
            case Slot::State::Generate:
                s.cache.push_back(s.pending);
                s.pending = -1;
                sample_and_emit(ms, s, t1);
                break;
            case Slot::State::Prefill: {
                const auto first = s.prompt.begin() + static_cast<std::ptrdiff_t>(s.n_past);
                s.cache.insert(s.cache.end(), first, first + static_cast<std::ptrdiff_t>(s.n_in_batch));
                s.n_past += s.n_in_batch;
                if (s.n_past == s.prompt.size()) {
                    if (s.task->gen.n_predict == 0) {
                        s.timings.prompt_ms = ms_between(s.t_assigned, t1);
                        finish(ms, s, "length", "none", t1, false);
                    } else {
                        s.state = Slot::State::Generate;
                        sample_and_emit(ms, s, t1);
                    }
                }
                break;
            }
            case Slot::State::Warm: {
                const auto first = s.warm.begin() + static_cast<std::ptrdiff_t>(s.cache.size());
                s.cache.insert(s.cache.end(), first, first + static_cast<std::ptrdiff_t>(s.n_in_batch));
                if (s.cache.size() == s.warm.size()) {
                    s.state = Slot::State::Idle;
                    s.warm.clear();
                    ms.c_warmed->inc();
                }
                break;
            }
            case Slot::State::Idle: break;
        }
    }
    return true;
}

void Engine::sample_and_emit(ModelState& ms, Slot& s, TimePoint now) {
    const auto& m = *ms.model;
    const Token tok = llama_sampler_sample(s.smpl, m.ctx(), s.out_idx);
    ++s.n_generated;
    const bool first = s.n_generated == 1;
    if (first) {
        s.t_first = now;
        s.timings.ttft_ms = ms_between(s.task->t_submit, now);
        s.timings.prompt_ms = ms_between(s.t_assigned, now);
    }
    if (m.is_eog(tok)) {
        finish(ms, s, "stop", "eos", now, true);
        return;
    }
    std::string text = std::move(s.utf8_tail);
    s.utf8_tail.clear();
    text += m.piece(tok);
    const size_t incomplete = utf8_incomplete_tail(text);
    if (incomplete > 0) {
        s.utf8_tail = text.substr(text.size() - incomplete);
        text.resize(text.size() - incomplete);
    }
    auto r = s.stop->feed(text, now, s.t_first);
    if (!r.emit.empty() || first) {
        Event e;
        e.kind = Event::Kind::Text;
        e.text = std::move(r.emit);
        s.task->ch->push(std::move(e));
    }
    if (r.stop) {
        finish(ms, s, "stop", r.reason == "word" ? "word" : r.reason == "indent" ? "indent" : "time", now, false);
        return;
    }
    if (s.n_generated >= s.task->gen.n_predict) {
        finish(ms, s, "length", "limit", now, true);
        return;
    }
    if (s.cache.size() + 1 >= static_cast<size_t>(m.n_ctx_slot())) {
        finish(ms, s, "length", "context", now, true);
        return;
    }
    s.pending = tok;
}

void Engine::finish(ModelState& ms, Slot& s, const char* finish_reason, const char* stop_type, TimePoint now,
                    bool flush) {
    auto& task = *s.task;
    if (flush && s.stop) {
        std::string rest = s.stop->flush();
        if (!rest.empty()) {
            Event e;
            e.kind = Event::Kind::Text;
            e.text = std::move(rest);
            task.ch->push(std::move(e));
        }
    }
    Timings t = s.timings;
    t.n_generated = s.n_generated;
    t.gen_ms = s.n_generated > 0 ? ms_between(s.t_first, now) : 0.0;
    t.total_ms = ms_between(task.t_submit, now);
    if (s.n_generated == 0 && t.prompt_ms == 0) t.prompt_ms = ms_between(s.t_assigned, now);

    const metrics::Labels l = {{"model", ms.model->id()}, {"kind", task.kind}};
    if (s.n_generated > 0) {
        metrics_
            .histogram("opca_inferd_ttft_seconds", "Time from request to first token", metrics::Registry::latency_buckets_seconds(), l)
            .observe(t.ttft_ms / 1000.0);
    }
    metrics_
        .histogram("opca_inferd_request_seconds", "Time from request to last token", metrics::Registry::latency_buckets_seconds(), l)
        .observe(t.total_ms / 1000.0);
    metrics_
        .histogram("opca_inferd_queue_seconds", "Time waiting for a slot", metrics::Registry::latency_buckets_seconds(), l)
        .observe(t.queue_ms / 1000.0);
    metrics_
        .counter("opca_inferd_requests_total", "Requests by outcome",
                 {{"model", ms.model->id()}, {"kind", task.kind}, {"outcome", "ok"}})
        .inc();
    ms.c_generated->inc(s.n_generated);

    Event done;
    done.kind = Event::Kind::Done;
    done.finish_reason = finish_reason;
    done.stop_type = stop_type;
    done.timings = t;
    task.ch->push(std::move(done));
    OPCA_LOG_DEBUG("engine",
                   "req=%llu model=%s kind=%s slot=%d prompt=%d cached=%d gen=%d queue=%.1fms ttft=%.1fms total=%.1fms "
                   "stop=%s%s%s",
                   static_cast<unsigned long long>(task.id), ms.model->id().c_str(), task.kind.c_str(), s.id,
                   t.n_prompt, t.n_cached, t.n_generated, t.queue_ms, t.ttft_ms, t.total_ms, stop_type,
                   t.truncated ? " truncated" : "", t.shrunk ? " shrunk" : "");
    release(ms, s, true);
}

void Engine::fail(ModelState& ms, Slot& s, int status, const std::string& message) {
    Event e;
    e.kind = Event::Kind::Error;
    e.status = status;
    e.error = message;
    s.task->ch->push(std::move(e));
    metrics_
        .counter("opca_inferd_requests_total", "Requests by outcome",
                 {{"model", ms.model->id()}, {"kind", s.task->kind}, {"outcome", "error"}})
        .inc();
    // The sequence may hold a partial batch: drop it.
    llama_memory_seq_rm(llama_get_memory(ms.model->ctx()), s.id, -1, -1);
    s.cache.clear();
    s.warm_next.clear();
    release(ms, s, false);
}

void Engine::release(ModelState& ms, Slot& s, bool warm) {
    if (s.smpl) {
        llama_sampler_free(s.smpl);
        s.smpl = nullptr;
    }
    s.task.reset();
    s.stop.reset();
    s.prompt.clear();
    s.pending = -1;
    s.state = Slot::State::Idle;
    s.last_used = ++tick_;
    if (!warm || s.warm_next.empty()) {
        s.warm_next.clear();
        return;
    }
    s.warm = std::move(s.warm_next);
    s.warm_next.clear();
    const size_t keep = common_prefix(s.cache, s.warm);
    if (keep >= s.warm.size()) {
        s.warm.clear();
        return;
    }
    llama_memory_seq_rm(llama_get_memory(ms.model->ctx()), s.id, static_cast<llama_pos>(keep), -1);
    s.cache.resize(keep);
    s.state = Slot::State::Warm;
}

bool Engine::step_embed(ModelState& ms, Priority which, size_t token_cap) {
    const auto& m = *ms.model;
    llama_batch_ext_clear(ms.batch);
    // Inputs cannot be split across steps (pooling needs the whole sequence), so the cap admits at
    // least one input.
    size_t budget = static_cast<size_t>(m.n_batch());
    size_t cap = std::min(token_cap, budget);
    size_t n_tokens = 0;
    struct Item {
        Task* task;
        size_t input;
        int seq;
    };
    std::vector<Item> items;
    const auto now = Clock::now();
    for (auto& task : ms.queue) {
        if (!task->embed || task->emb.priority != which) continue;
        while (task->next_input < task->emb.inputs.size() && items.size() < ms.slots.size()) {
            const auto& in = task->emb.inputs[task->next_input];
            if (in.size() > budget || (!items.empty() && n_tokens + in.size() > cap)) break;
            const int seq = static_cast<int>(items.size());
            for (size_t i = 0; i < in.size(); ++i) {
                const int32_t idx = llama_batch_ext_add_token(ms.batch, seq, in[i]);
                if (idx < 0) throw std::logic_error("batch overflow");
                const auto pos = static_cast<llama_pos>(i);
                llama_batch_ext_set_pos(ms.batch, idx, &pos);
                llama_batch_ext_set_output_embd(ms.batch, idx, true);
            }
            if (task->t_started == Clock::time_point{}) task->t_started = now;
            items.push_back({task.get(), task->next_input, seq});
            budget -= in.size();
            n_tokens += in.size();
            ++task->next_input;
        }
        if (items.size() >= ms.slots.size() || budget == 0 || n_tokens >= cap) break;
        if (task->next_input < task->emb.inputs.size()) break;  // keep inputs of one request in order
    }
    if (items.empty()) return false;

    const auto t0 = Clock::now();
    const int32_t ret = llama_process(m.ctx(), LLAMA_PROCESS_TYPE_DECODE, ms.batch);
    // On a GPU llama_process returns once the work is queued; wait for it so step times (and with
    // them the scheduler's token budgets and the reported time to first token) are real.
    if (ret == 0) llama_synchronize(m.ctx());
    const auto t1 = Clock::now();
    ms.last_step = t1;
    const double step_ms = ms_between(t0, t1);
    ms.h_step->observe(step_ms / 1000.0);
    if (ret == 0) ms.cost.observe(static_cast<double>(n_tokens), step_ms);

    auto fail_task = [&](Task& t, const std::string& message) {
        Event e;
        e.kind = Event::Kind::Error;
        e.status = 500;
        e.error = message;
        t.ch->push(std::move(e));
        t.next_input = t.emb.inputs.size();
        t.done_inputs = t.emb.inputs.size() + 1;  // marks it for removal below
        metrics_
            .counter("opca_inferd_requests_total", "Requests by outcome",
                     {{"model", m.id()}, {"kind", "embed"}, {"outcome", "error"}})
            .inc();
    };
    const auto n_embd = static_cast<size_t>(m.n_embd());
    if (ret != 0) {
        OPCA_LOG_ERROR("engine", "model %s: embedding llama_process returned %d", m.id().c_str(), ret);
        for (auto& it : items) {
            if (it.task->done_inputs <= it.task->emb.inputs.size()) fail_task(*it.task, "embedding failed");
        }
    } else {
        for (auto& it : items) {
            Task& t = *it.task;
            if (t.done_inputs > t.emb.inputs.size()) continue;
            const float* e = llama_get_embeddings_seq(m.ctx(), it.seq);
            if (!e) {
                fail_task(t, "the model returned no embedding");
                continue;
            }
            const size_t dims = t.emb.dimensions > 0 ? static_cast<size_t>(t.emb.dimensions) : n_embd;
            std::vector<float> v(e, e + dims);
            double norm = 0;
            for (float x : v) norm += static_cast<double>(x) * x;
            norm = std::sqrt(norm);
            if (norm > 0) {
                for (auto& x : v) x = static_cast<float>(x / norm);
            }
            t.results[it.input] = std::move(v);
            ++t.done_inputs;
        }
    }
    llama_memory_clear(llama_get_memory(m.ctx()), true);

    auto& q = ms.queue;
    q.erase(std::remove_if(q.begin(), q.end(),
                           [&](const std::shared_ptr<Task>& t) {
                               if (!t->embed || t->done_inputs < t->emb.inputs.size()) return false;
                               dequeued(*t);
                               if (t->done_inputs == t->emb.inputs.size()) {
                                   Event done;
                                   done.kind = Event::Kind::Done;
                                   done.finish_reason = "stop";
                                   done.stop_type = "none";
                                   size_t input_tokens = 0;
                                   for (const auto& in : t->emb.inputs) input_tokens += in.size();
                                   done.timings.n_prompt = static_cast<int>(input_tokens);
                                   done.timings.queue_ms = ms_between(t->t_submit, t->t_started);
                                   done.timings.total_ms = ms_between(t->t_submit, t1);
                                   done.embeddings = std::move(t->results);
                                   const metrics::Labels l = {{"model", m.id()}, {"kind", "embed"}};
                                   metrics_
                                       .histogram("opca_inferd_request_seconds", "Time from request to last token",
                                                  metrics::Registry::latency_buckets_seconds(), l)
                                       .observe(done.timings.total_ms / 1000.0);
                                   metrics_
                                       .counter("opca_inferd_requests_total", "Requests by outcome",
                                                {{"model", m.id()}, {"kind", "embed"}, {"outcome", "ok"}})
                                       .inc();
                                   ms.c_prompt->inc(static_cast<double>(input_tokens));
                                   t->ch->push(std::move(done));
                               }
                               return true;
                           }),
            q.end());
    return true;
}

}  // namespace opca::inferd
