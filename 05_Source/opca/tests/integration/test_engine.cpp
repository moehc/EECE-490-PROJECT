// Engine tests against the generated tiny model: real llama.cpp tokenization, batching, KV cache,
// sampling, embeddings and LoRA. Output text is meaningless; the tests check mechanics.

#include "opca/common/sha256.hpp"
#include "opca/inferd/engine.hpp"
#include "opca/inferd/protocol.hpp"
#include "test_env.hpp"
#include "tiny_model.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <thread>

namespace {

using namespace opca::inferd;
using opca::testing::TinyConfig;
using json = nlohmann::json;

struct Result {
    std::string text;
    int text_events = 0;
    std::optional<Event> done;
    std::optional<Event> error;
};

Result collect(const std::shared_ptr<Channel>& ch, std::chrono::seconds timeout = std::chrono::seconds(120)) {
    Result r;
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (std::chrono::steady_clock::now() < deadline) {
        auto ev = ch->pop(std::chrono::milliseconds(100));
        if (!ev) continue;
        if (ev->kind == Event::Kind::Text) {
            r.text += ev->text;
            ++r.text_events;
        } else if (ev->kind == Event::Kind::Done) {
            r.done = std::move(*ev);
            return r;
        } else {
            r.error = std::move(*ev);
            return r;
        }
    }
    ADD_FAILURE() << "request timed out";
    return r;
}

class EngineTest : public ::testing::Test {
protected:
    void start(const TinyConfig& tc = {}) {
        cfg_ = parse_config(opca::testing::tiny_config_toml(tc));
        engine_ = std::make_unique<Engine>(cfg_, registry_);
        engine_->load();
        engine_->start();
    }
    void TearDown() override {
        if (engine_) engine_->stop();
    }
    GenRequest infill(const std::string& prefix, int n_predict, const std::string& scope = "s",
                      json extra = json::array()) {
        protocol::Caller caller;
        caller.scope = scope;
        json body = {{"input_prefix", prefix}, {"input_suffix", "\n    return result\n"}, {"input_extra", extra},
                     {"n_predict", n_predict}, {"temperature", 0}, {"ignore_eos", true}};
        return protocol::parse_infill(body, *engine_, caller).req;
    }
    GenRequest chat(const std::string& text, int n_predict) {
        json body = {{"messages", {{{"role", "user"}, {"content", text}}}}, {"max_tokens", n_predict}, {"ignore_eos", true}};
        return protocol::parse_chat(body, *engine_, protocol::Caller{}).req;
    }
    double metric(const std::string& series) {
        const std::string text = registry_.render();
        const auto pos = text.find(series + " ");
        return pos == std::string::npos ? 0.0 : std::stod(text.substr(pos + series.size() + 1));
    }

    Config cfg_;
    opca::metrics::Registry registry_;
    std::unique_ptr<Engine> engine_;
};

TEST_F(EngineTest, InfillGeneratesTheRequestedTokens) {
    start();
    auto r = collect(engine_->submit(infill("def add(a, b):\n    ", 16)));
    ASSERT_TRUE(r.done) << (r.error ? r.error->error : "");
    EXPECT_EQ(r.done->finish_reason, "length");
    EXPECT_EQ(r.done->stop_type, "limit");
    EXPECT_EQ(r.done->timings.n_generated, 16);
    EXPECT_GT(r.done->timings.n_prompt, 10);
    EXPECT_GT(r.done->timings.ttft_ms, 0.0);
    EXPECT_GE(r.text_events, 1);
}

TEST_F(EngineTest, ChatUsesTheModelTemplate) {
    start();
    auto req = chat("hello", 8);
    EXPECT_NE(std::find(req.prompt.begin(), req.prompt.end(), opca::testing::tiny::kImStart), req.prompt.end());
    auto r = collect(engine_->submit(std::move(req)));
    ASSERT_TRUE(r.done);
    EXPECT_EQ(r.done->timings.n_generated, 8);
}

TEST_F(EngineTest, PromptCacheIsReusedOnlyWithinAScope) {
    start();
    const std::string prefix = "import os\n\ndef walk(root):\n    for dirpath, dirs, files in os.walk(root):\n        ";
    auto a = collect(engine_->submit(infill(prefix, 4, "alice")));
    ASSERT_TRUE(a.done);
    EXPECT_EQ(a.done->timings.n_cached, 0);
    auto b = collect(engine_->submit(infill(prefix, 4, "alice")));
    ASSERT_TRUE(b.done);
    EXPECT_EQ(b.done->timings.n_cached, b.done->timings.n_prompt - 1);
    auto c = collect(engine_->submit(infill(prefix, 4, "bob")));
    ASSERT_TRUE(c.done);
    EXPECT_EQ(c.done->timings.n_cached, 0) << "another scope must not reuse alice's cache";
}

TEST_F(EngineTest, KvShiftingReusesAMovedChunk) {
    TinyConfig tc;
    tc.extra_toml = "[engine]\ncache_reuse_min_chunk = 32\n";
    start(tc);
    auto seq = [](int base, int n, int mul) {
        std::vector<Token> v;
        for (int i = 0; i < n; ++i) v.push_back(static_cast<Token>(32 + (base + i * mul) % 200));
        return v;
    };
    const auto H = seq(0, 64, 1), X = seq(17, 64, 3), Y = seq(41, 200, 7), Z = seq(5, 5, 11);
    GenRequest a;
    a.role = "fim";
    a.scope = "s";
    a.n_predict = 1;
    a.prompt = H;
    a.prompt.insert(a.prompt.end(), X.begin(), X.end());
    a.prompt.insert(a.prompt.end(), Y.begin(), Y.end());
    ASSERT_TRUE(collect(engine_->submit(a)).done);
    GenRequest b = a;
    b.prompt = H;
    b.prompt.insert(b.prompt.end(), Y.begin(), Y.end());
    b.prompt.insert(b.prompt.end(), Z.begin(), Z.end());
    auto r = collect(engine_->submit(b));
    ASSERT_TRUE(r.done);
    EXPECT_EQ(r.done->timings.n_cached, 64 + 200) << "the header and the shifted chunk are reused";
}

TEST_F(EngineTest, ConcurrentRequestsShareTheBatch) {
    start();
    std::vector<std::shared_ptr<Channel>> chans;
    for (int i = 0; i < 6; ++i) chans.push_back(engine_->submit(infill("x = " + std::to_string(i) + "\n", 8, "u" + std::to_string(i))));
    for (auto& ch : chans) {
        auto r = collect(ch);
        ASSERT_TRUE(r.done);
        EXPECT_EQ(r.done->timings.n_generated, 8);
    }
}

TEST_F(EngineTest, CancelFreesTheSlot) {
    start();
    auto ch = engine_->submit(chat("write a lot", 1500));
    auto first = ch->pop(std::chrono::seconds(60));
    ASSERT_TRUE(first);
    ASSERT_EQ(first->kind, Event::Kind::Text);
    ch->cancel();
    // A chat may use one of the two slots; the next chat only runs once the cancelled one is gone.
    auto r = collect(engine_->submit(chat("short", 4)), std::chrono::seconds(60));
    ASSERT_TRUE(r.done);
    EXPECT_EQ(metric("opca_inferd_requests_total{model=\"tiny\",kind=\"chat\",outcome=\"cancelled\"}"), 1.0);
}

TEST_F(EngineTest, CompletionsKeepASlotFreeOfChats) {
    start();  // 2 slots
    auto chat1 = engine_->submit(chat("long answer one", 1500));
    auto chat2 = engine_->submit(chat("long answer two", 1500));
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    auto r = collect(engine_->submit(infill("y = ", 4)));
    ASSERT_TRUE(r.done);
    EXPECT_FALSE(chat2->pop(std::chrono::milliseconds(0))) << "chat 2 waits for chat 1; the completion did not";
    chat1->cancel();
    chat2->cancel();
}

TEST_F(EngineTest, ColdSlotPromptIsShrunkThenWarmed) {
    TinyConfig tc;
    tc.extra_toml = "[fim]\ncold_prefill_budget_ms = 1\ncold_prompt_tokens_default = 64\n";
    start(tc);
    std::string prefix;
    for (int i = 0; i < 12; ++i) prefix += "total += values[" + std::to_string(i) + "] * weights[" + std::to_string(i) + "]\n";
    const json extra = json::array({{{"filename", "a.py"}, {"text", std::string(300, 'a')}},
                                    {{"filename", "b.py"}, {"text", std::string(300, 'b')}}});
    const auto full = infill(prefix, 4, "s", extra);
    auto first = collect(engine_->submit(full));
    ASSERT_TRUE(first.done);
    EXPECT_TRUE(first.done->timings.shrunk);
    EXPECT_FALSE(first.done->timings.truncated) << "the prompt fits the section limits";
    EXPECT_LT(first.done->timings.n_prompt, static_cast<int>(full.prompt.size()));
    EXPECT_EQ(metric("opca_inferd_fim_shrunk_total{model=\"tiny\"}"), 1.0);
    // The full prompt is evaluated in the background while the slot is idle (slower when the
    // machine is busy running other tests, hence a wait on the metric rather than a fixed sleep).
    for (int i = 0; i < 300 && metric("opca_inferd_fim_warmed_total{model=\"tiny\"}") < 1.0; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    EXPECT_EQ(metric("opca_inferd_fim_warmed_total{model=\"tiny\"}"), 1.0);
    auto second = collect(engine_->submit(full));
    ASSERT_TRUE(second.done);
    EXPECT_FALSE(second.done->timings.shrunk);
    EXPECT_EQ(second.done->timings.n_prompt, static_cast<int>(full.prompt.size()));
    EXPECT_EQ(second.done->timings.n_cached, second.done->timings.n_prompt - 1);
}

TEST_F(EngineTest, WarmUpRequestEvaluatesThePromptOnly) {
    start();
    auto req = infill("def f():\n    ", 0);
    EXPECT_EQ(req.priority, Priority::Background);
    auto r = collect(engine_->submit(std::move(req)));
    ASSERT_TRUE(r.done);
    EXPECT_EQ(r.done->timings.n_generated, 0);
    EXPECT_EQ(r.done->stop_type, "none");
}

TEST_F(EngineTest, EmbeddingsAreNormalisedAndTruncated) {
    start();
    json body = {{"input", {"int main() { return 0; }", "int main() { return 0; }", "SELECT * FROM users"}},
                 {"dimensions", 32}};
    auto plan = protocol::parse_embeddings(body, *engine_, protocol::Caller{});
    auto r = collect(engine_->submit(plan.req));
    ASSERT_TRUE(r.done) << (r.error ? r.error->error : "");
    ASSERT_EQ(r.done->embeddings.size(), 3u);
    auto dot = [](const std::vector<float>& a, const std::vector<float>& b) {
        double d = 0;
        for (size_t i = 0; i < a.size(); ++i) d += static_cast<double>(a[i]) * b[i];
        return d;
    };
    for (const auto& e : r.done->embeddings) {
        ASSERT_EQ(e.size(), 32u);
        EXPECT_NEAR(dot(e, e), 1.0, 1e-4);
    }
    EXPECT_NEAR(dot(r.done->embeddings[0], r.done->embeddings[1]), 1.0, 1e-4);
    EXPECT_LT(dot(r.done->embeddings[0], r.done->embeddings[2]), 0.9999);
}

TEST_F(EngineTest, RejectsPromptsThatDoNotFit) {
    start();
    GenRequest r;
    r.role = "fim";
    r.prompt.assign(2040, 65);
    r.n_predict = 64;
    try {
        engine_->submit(r);
        FAIL() << "expected EngineError";
    } catch (const EngineError& e) {
        EXPECT_EQ(e.status, 400);
    }
    GenRequest unknown;
    unknown.role = "review";
    unknown.prompt = {65};
    EXPECT_THROW(engine_->submit(unknown), EngineError);
}

TEST_F(EngineTest, RejectsAnInvalidGrammar) {
    start();
    GenRequest r;
    r.role = "fim";
    r.prompt = {65, 66};
    r.sampling.grammar = "root ::= (";
    EXPECT_THROW(engine_->submit(r), EngineError);
}

TEST_F(EngineTest, GrammarConstrainsTheOutput) {
    start();
    GenRequest r;
    r.role = "fim";
    r.prompt = {65, 66, 67};
    r.n_predict = 6;
    r.sampling.grammar = "root ::= [0-9]+";
    r.sampling.ignore_eos = true;
    auto res = collect(engine_->submit(r));
    ASSERT_TRUE(res.done);
    EXPECT_FALSE(res.text.empty());
    EXPECT_EQ(res.text.find_first_not_of("0123456789"), std::string::npos) << res.text;
}

TEST(EngineLoad, LoraChangesTheModelOutput) {
    auto generate = [](bool lora) {
        TinyConfig tc;
        tc.lora = lora;
        tc.embed = false;
        opca::metrics::Registry reg;
        Engine e(parse_config(opca::testing::tiny_config_toml(tc)), reg);
        e.load();
        e.start();
        GenRequest r;
        r.role = "fim";
        r.prompt = {72, 101, 108, 108, 111};
        r.n_predict = 24;
        r.sampling.temperature = 0;
        r.sampling.ignore_eos = true;
        auto res = collect(e.submit(r));
        e.stop();
        EXPECT_TRUE(res.done);
        return res.text;
    };
    EXPECT_NE(generate(false), generate(true));
}

TEST(EngineLoad, VerifiesChecksums) {
    const auto& files = opca::testing::tiny_files();
    EXPECT_NO_THROW(verify_sha256(files.model, opca::sha256_file(files.model), "model"));
    EXPECT_THROW(verify_sha256(files.model, std::string(64, '0'), "model"), std::runtime_error);
    TinyConfig tc;
    tc.embed = false;
    auto cfg = parse_config(opca::testing::tiny_config_toml(tc));
    cfg.models[0].sha256 = std::string(64, 'f');
    opca::metrics::Registry reg;
    Engine e(cfg, reg);
    EXPECT_THROW(e.load(), std::runtime_error);
}

TEST(EngineLoad, MissingModelFile) {
    TinyConfig tc;
    tc.embed = false;
    auto cfg = parse_config(opca::testing::tiny_config_toml(tc));
    cfg.models[0].path = "/nonexistent/model.gguf";
    opca::metrics::Registry reg;
    Engine e(cfg, reg);
    EXPECT_THROW(e.load(), std::runtime_error);
}

TEST(EngineLoad, ModelWithoutFimTokensRejectsInfill) {
    auto toml = opca::testing::tiny_config_toml({});
    const auto& f = opca::testing::tiny_files();
    toml.replace(toml.find(f.model), f.model.size(), f.model_no_fim);
    opca::metrics::Registry reg;
    Engine e(parse_config(toml), reg);
    e.load();
    json body = {{"input_prefix", "a"}, {"input_suffix", "b"}};
    try {
        protocol::parse_infill(body, e, protocol::Caller{});
        FAIL() << "expected ApiError";
    } catch (const protocol::ApiError& err) {
        EXPECT_EQ(err.status, 400);
    }
}

}  // namespace
