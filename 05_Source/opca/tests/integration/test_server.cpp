// HTTP API tests: an in-process server on 127.0.0.1 with the tiny models, driven by an HTTP client.

#include "opca/common/sse.hpp"
#include "opca/common/keys.hpp"
#include "opca/inferd/engine.hpp"
#include "opca/inferd/protocol.hpp"
#include "opca/inferd/server.hpp"
#include "test_env.hpp"
#include "tls_certs.hpp"

#include <httplib.h>

#include <gtest/gtest.h>

#include <cstring>
#include <thread>

namespace {

using namespace opca;
using namespace opca::inferd;
using json = nlohmann::json;
using opca::testing::TinyConfig;

struct Running {
    opca::metrics::Registry registry;
    std::unique_ptr<Engine> engine;
    std::unique_ptr<Server> server;
    std::thread thread;
    int port = 0;

    Running(const TinyConfig& tc, KeyStore keys = {}) {
        const Config cfg = parse_config(opca::testing::tiny_config_toml(tc));
        engine = std::make_unique<Engine>(cfg, registry);
        engine->load();
        engine->start();
        server = std::make_unique<Server>(cfg, *engine, registry, std::move(keys));
        port = server->bind();
        thread = std::thread([this] { server->serve(); });
        for (int i = 0; i < 100 && !server->running(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    ~Running() {
        server->stop();
        thread.join();
        engine->stop();
    }
};

std::vector<json> sse_events(const std::string& body, bool* done_marker = nullptr) {
    opca::SseParser p;
    std::vector<json> out;
    p.feed(body, [&](const std::string& d) {
        if (d == "[DONE]") {
            if (done_marker) *done_marker = true;
            return;
        }
        out.push_back(json::parse(d));
    });
    return out;
}

class ServerTest : public ::testing::Test {
protected:
    static void SetUpTestSuite() { srv_ = new Running(TinyConfig{}); }
    static void TearDownTestSuite() {
        delete srv_;
        srv_ = nullptr;
    }
    httplib::Client client() {
        httplib::Client c("127.0.0.1", srv_->port);
        c.set_read_timeout(120, 0);
        return c;
    }
    httplib::Result post(const std::string& path, const json& body) {
        return client().Post(path, body.dump(), "application/json");
    }
    static Running* srv_;
};
Running* ServerTest::srv_ = nullptr;

TEST_F(ServerTest, HealthAndModels) {
    auto h = client().Get("/health");
    ASSERT_TRUE(h);
    EXPECT_EQ(h->status, 200);
    EXPECT_EQ(json::parse(h->body)["status"], "ok");
    auto m = client().Get("/v1/models");
    ASSERT_TRUE(m);
    ASSERT_EQ(m->status, 200);
    const auto data = json::parse(m->body)["data"];
    ASSERT_EQ(data.size(), 2u);
    EXPECT_EQ(data[0]["id"], "tiny");
    EXPECT_EQ(data[1]["roles"][0], "embed");
}

TEST_F(ServerTest, InfillNonStreaming) {
    auto r = post("/infill", {{"input_prefix", "def f(x):\n    "}, {"input_suffix", "\n"}, {"n_predict", 8}, {"ignore_eos", true},
                              {"input_extra", {{{"filename", "util.py"}, {"text", "def g():\n    pass\n"}}}}});
    ASSERT_TRUE(r);
    ASSERT_EQ(r->status, 200) << r->body;
    const auto j = json::parse(r->body);
    EXPECT_TRUE(j["content"].is_string());
    EXPECT_EQ(j["stop"], true);
    EXPECT_EQ(j["tokens_predicted"], 8);
    EXPECT_GT(j["tokens_evaluated"].get<int>(), 0);
    EXPECT_TRUE(j["timings"].contains("prompt_ms"));
    EXPECT_EQ(j["model"], "tiny");
}

TEST_F(ServerTest, InfillStreaming) {
    auto r = post("/infill", {{"input_prefix", "a = "}, {"input_suffix", ""}, {"n_predict", 6}, {"stream", true}, {"ignore_eos", true}});
    ASSERT_TRUE(r);
    ASSERT_EQ(r->status, 200);
    EXPECT_EQ(r->get_header_value("Content-Type"), "text/event-stream");
    const auto events = sse_events(r->body);
    ASSERT_GE(events.size(), 2u);
    EXPECT_EQ(events.front()["stop"], false);
    EXPECT_EQ(events.back()["stop"], true);
    EXPECT_EQ(events.back()["tokens_predicted"], 6);
    const auto& t = events.back()["timings"];
    EXPECT_GT(t["http_pre_ms"].get<double>(), 0.0);
    EXPECT_GE(t["http_first_write_ms"].get<double>(), t["http_pre_ms"].get<double>());
}

TEST_F(ServerTest, OpenAiCompletionWithSuffixIsFim) {
    auto r = post("/v1/completions", {{"prompt", "for i in range(10):\n    "}, {"suffix", "\nprint('done')\n"}, {"max_tokens", 5},
                                      {"ignore_eos", true}, {"temperature", 0}});
    ASSERT_TRUE(r);
    ASSERT_EQ(r->status, 200) << r->body;
    const auto j = json::parse(r->body);
    EXPECT_EQ(j["object"], "text_completion");
    EXPECT_EQ(j["choices"][0]["finish_reason"], "length");
    EXPECT_EQ(j["usage"]["completion_tokens"], 5);
    EXPECT_EQ(j["id"].get<std::string>().rfind("cmpl-", 0), 0u);
}

// Continue's llama.cpp provider templates the FIM prompt itself and posts it to /completion.
TEST_F(ServerTest, NativeCompletionRecognisesClientTemplatedFim) {
    const std::string prompt = "<|file_sep|>util.py\ndef g():\n    pass\n<|file_sep|>main.py\n<|fim_prefix|>def f(x):\n    "
                               "<|fim_suffix|>\n<|fim_middle|>";
    auto r = post("/completion", {{"prompt", prompt}, {"stream", true}, {"n_predict", 6}, {"ignore_eos", true}, {"temperature", 0.01},
                                  {"top_k", 40}, {"top_p", 0.9}, {"min_p", 0.05}, {"frequency_penalty", 0}, {"presence_penalty", 0},
                                  {"stop", {"<|endoftext|>", "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>", "<|fim_pad|>",
                                            "<|repo_name|>", "<|file_sep|>", "<|im_start|>", "<|im_end|>", "/src/",
                                            "#- coding: utf-8", "```", "\n\n\n"}}});
    ASSERT_TRUE(r);
    ASSERT_EQ(r->status, 200) << r->body;
    const auto events = sse_events(r->body);
    ASSERT_GE(events.size(), 2u);
    EXPECT_EQ(events.back()["stop"], true);
    const int n = events.back()["tokens_predicted"].get<int>();  // a stop string may end it early
    EXPECT_GE(n, 1);
    EXPECT_LE(n, 6);

    // Served exactly as the structured /infill request with the same pieces would be.
    const protocol::Caller caller;
    const auto native = protocol::parse_completion_native(json{{"prompt", prompt}, {"n_predict", 6}}, *srv_->engine, caller);
    const auto infill = protocol::parse_infill(
        json{{"input_prefix", "def f(x):\n    "}, {"input_suffix", "\n"}, {"filename", "main.py"}, {"n_predict", 6},
             {"input_extra", {{{"filename", "util.py"}, {"text", "def g():\n    pass\n"}}}}},
        *srv_->engine, caller);
    EXPECT_EQ(native.req.role, "fim");
    EXPECT_EQ(native.format, protocol::Format::Infill);
    EXPECT_EQ(native.req.prompt, infill.req.prompt);
    // So is the OpenAI-style completion carrying the same text.
    const auto oai = protocol::parse_completions(json{{"prompt", prompt}, {"max_tokens", 6}}, *srv_->engine, caller);
    EXPECT_EQ(oai.req.prompt, infill.req.prompt);
    EXPECT_EQ(oai.format, protocol::Format::Completion);
}

TEST_F(ServerTest, NativeCompletionWithAPlainPrompt) {
    auto r = post("/completion", {{"prompt", "x = "}, {"n_predict", 4}, {"ignore_eos", true}});
    ASSERT_TRUE(r);
    ASSERT_EQ(r->status, 200) << r->body;
    const auto j = json::parse(r->body);
    EXPECT_EQ(j["tokens_predicted"], 4);
    EXPECT_TRUE(j["content"].is_string());
    EXPECT_EQ(post("/completion", {{"n_predict", 4}})->status, 400);
}

TEST_F(ServerTest, OpenAiCompletionStreamEndsWithDone) {
    auto r = post("/v1/completions", {{"prompt", "x"}, {"max_tokens", 4}, {"stream", true}, {"ignore_eos", true}});
    ASSERT_TRUE(r);
    ASSERT_EQ(r->status, 200);
    bool done = false;
    const auto events = sse_events(r->body, &done);
    EXPECT_TRUE(done);
    ASSERT_FALSE(events.empty());
    EXPECT_EQ(events.back()["choices"][0]["finish_reason"], "length");
}

TEST_F(ServerTest, ChatNonStreaming) {
    auto r = post("/v1/chat/completions",
                  {{"model", "anything"}, {"messages", {{{"role", "system"}, {"content", "be brief"}}, {{"role", "user"}, {"content", "hi"}}}},
                   {"max_tokens", 6}, {"ignore_eos", true}});
    ASSERT_TRUE(r);
    ASSERT_EQ(r->status, 200) << r->body;
    const auto j = json::parse(r->body);
    EXPECT_EQ(j["object"], "chat.completion");
    EXPECT_EQ(j["choices"][0]["message"]["role"], "assistant");
    EXPECT_EQ(j["usage"]["completion_tokens"], 6);
    EXPECT_EQ(j["model"], "tiny");
}

TEST_F(ServerTest, ChatStreamingWithUsage) {
    json parts = json::array();
    parts.push_back({{"type", "text"}, {"text", "hello "}});
    parts.push_back({{"type", "text"}, {"text", "there"}});
    json message = {{"role", "user"}, {"content", parts}};
    json body = {{"messages", json::array({message})},
                 {"max_tokens", 5},
                 {"stream", true},
                 {"stream_options", {{"include_usage", true}}},
                 {"ignore_eos", true}};
    auto r = post("/v1/chat/completions", body);
    ASSERT_TRUE(r);
    ASSERT_EQ(r->status, 200) << r->body;
    bool done = false;
    const auto events = sse_events(r->body, &done);
    EXPECT_TRUE(done);
    ASSERT_GE(events.size(), 3u);
    EXPECT_EQ(events.front()["choices"][0]["delta"]["role"], "assistant");
    const auto& usage_chunk = events.back();
    EXPECT_TRUE(usage_chunk["choices"].empty());
    EXPECT_EQ(usage_chunk["usage"]["completion_tokens"], 5);
    EXPECT_EQ(events[events.size() - 2]["choices"][0]["finish_reason"], "length");
}

TEST_F(ServerTest, EmbeddingsFloatAndBase64Agree) {
    auto f = post("/v1/embeddings", {{"input", {"alpha", "beta"}}, {"dimensions", 16}});
    ASSERT_TRUE(f);
    ASSERT_EQ(f->status, 200) << f->body;
    const auto jf = json::parse(f->body);
    ASSERT_EQ(jf["data"].size(), 2u);
    EXPECT_EQ(jf["data"][1]["index"], 1);
    const auto v = jf["data"][0]["embedding"].get<std::vector<float>>();
    ASSERT_EQ(v.size(), 16u);
    EXPECT_GT(jf["usage"]["prompt_tokens"].get<int>(), 0);

    auto b = post("/v1/embeddings", {{"input", "alpha"}, {"dimensions", 16}, {"encoding_format", "base64"}});
    ASSERT_TRUE(b);
    ASSERT_EQ(b->status, 200);
    const std::string encoded = json::parse(b->body)["data"][0]["embedding"];
    static const std::string kAlphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string raw;
    uint32_t buf = 0;
    int bits = 0;
    for (char c : encoded) {
        if (c == '=') break;
        buf = (buf << 6) | static_cast<uint32_t>(kAlphabet.find(c));
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            raw += static_cast<char>((buf >> bits) & 0xFF);
        }
    }
    ASSERT_EQ(raw.size(), 16 * sizeof(float));
    std::vector<float> decoded(16);
    std::memcpy(decoded.data(), raw.data(), raw.size());
    for (size_t i = 0; i < 16; ++i) EXPECT_NEAR(decoded[i], v[i], 1e-5);
}

TEST_F(ServerTest, BackgroundEmbeddingsForIndexing) {
    auto r = client().Post("/v1/embeddings", httplib::Headers{{"X-OPCA-Priority", "background"}},
                           json({{"input", {"chunk one", "chunk two", "chunk three"}}}).dump(), "application/json");
    ASSERT_TRUE(r);
    ASSERT_EQ(r->status, 200) << r->body;
    EXPECT_EQ(json::parse(r->body)["data"].size(), 3u);
    auto bad = client().Post("/v1/embeddings", httplib::Headers{{"X-OPCA-Priority", "urgent"}},
                             json({{"input", "x"}}).dump(), "application/json");
    ASSERT_TRUE(bad);
    EXPECT_EQ(bad->status, 400);
}

TEST_F(ServerTest, ValidationErrorsAreOpenAiShaped) {
    auto bad_json = client().Post("/v1/chat/completions", "{not json", "application/json");
    ASSERT_TRUE(bad_json);
    EXPECT_EQ(bad_json->status, 400);
    EXPECT_EQ(json::parse(bad_json->body)["error"]["type"], "invalid_request_error");

    auto n2 = post("/v1/chat/completions", {{"messages", {{{"role", "user"}, {"content", "x"}}}}, {"n", 2}});
    ASSERT_TRUE(n2);
    EXPECT_EQ(n2->status, 400);
    EXPECT_EQ(json::parse(n2->body)["error"]["param"], "n");

    auto tools = post("/v1/chat/completions", {{"messages", {{{"role", "user"}, {"content", "x"}}}}, {"tools", json::array({1})}});
    ASSERT_TRUE(tools);
    EXPECT_EQ(tools->status, 400);

    auto sampler = post("/infill", {{"input_prefix", "a"}, {"samplers", {"mirostat"}}});
    ASSERT_TRUE(sampler);
    EXPECT_EQ(sampler->status, 400);

    auto temp = post("/v1/completions", {{"prompt", "a"}, {"temperature", 9}});
    ASSERT_TRUE(temp);
    EXPECT_EQ(temp->status, 400);

    auto missing = client().Get("/v2/nothing");
    ASSERT_TRUE(missing);
    EXPECT_EQ(missing->status, 404);
    EXPECT_TRUE(json::parse(missing->body).contains("error"));
}

TEST_F(ServerTest, ContextOverflowIs400) {
    auto r = post("/v1/completions", {{"prompt", std::string(3000, 'x')}, {"max_tokens", 8}});
    ASSERT_TRUE(r);
    EXPECT_EQ(r->status, 400);
}

TEST_F(ServerTest, MetricsExposeRequestsAndLatency) {
    post("/infill", {{"input_prefix", "m"}, {"n_predict", 2}, {"ignore_eos", true}});
    auto m = client().Get("/metrics");
    ASSERT_TRUE(m);
    ASSERT_EQ(m->status, 200);
    EXPECT_NE(m->body.find("opca_inferd_ttft_seconds_bucket{model=\"tiny\",kind=\"fim\",le=\"0.15\"}"), std::string::npos);
    EXPECT_NE(m->body.find("opca_inferd_http_requests_total{endpoint=\"infill\",status=\"200\"}"), std::string::npos);
    EXPECT_NE(m->body.find("opca_inferd_slots_total{model=\"tiny\"} 2"), std::string::npos);
}

TEST_F(ServerTest, ClientDisconnectCancelsTheRequest) {
    auto series = "opca_inferd_requests_total{model=\"tiny\",kind=\"chat\",outcome=\"cancelled\"}";
    auto cancelled = [&] {
        const std::string text = srv_->registry.render();
        const auto pos = text.find(series);
        return pos == std::string::npos ? 0.0 : std::stod(text.substr(pos + std::strlen(series) + 1));
    };
    const double before = cancelled();
    const json body = {{"messages", {{{"role", "user"}, {"content", "talk"}}}}, {"max_tokens", 1500}, {"stream", true}, {"ignore_eos", true}};
    const std::string payload = body.dump();
    int received = 0;
    auto c = client();
    c.Post("/v1/chat/completions", httplib::Headers{}, payload.size(),
           [&](size_t off, size_t len, httplib::DataSink& sink) {
               sink.write(payload.data() + off, len);
               return true;
           },
           "application/json",
           [&](const char*, size_t) { return ++received < 2; });  // hang up after the first chunk
    c.stop();
    bool seen = false;
    for (int i = 0; i < 100 && !seen; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        seen = cancelled() > before;
    }
    EXPECT_TRUE(seen) << "the server kept generating for a client that left";
}

TEST(ServerAuth, ApiKeysAndScopeForwarding) {
    const KeyStore keys = KeyStore::parse(key_file_line("dev-key", "dev", false) + "\n" + key_file_line("gw-key", "gateway", true) + "\n");
    TinyConfig tc;
    tc.embed = false;
    Running srv(tc, keys);
    httplib::Client c("127.0.0.1", srv.port);
    const std::string body = json({{"input_prefix", "a"}, {"n_predict", 1}}).dump();

    auto none = c.Post("/infill", body, "application/json");
    ASSERT_TRUE(none);
    EXPECT_EQ(none->status, 401);
    EXPECT_EQ(none->get_header_value("WWW-Authenticate"), "Bearer");

    auto wrong = c.Post("/infill", httplib::Headers{{"Authorization", "Bearer nope"}}, body, "application/json");
    ASSERT_TRUE(wrong);
    EXPECT_EQ(wrong->status, 401);

    auto ok = c.Post("/infill", httplib::Headers{{"Authorization", "Bearer dev-key"}}, body, "application/json");
    ASSERT_TRUE(ok);
    EXPECT_EQ(ok->status, 200);

    auto forbidden = c.Post("/infill", httplib::Headers{{"Authorization", "Bearer dev-key"}, {"X-OPCA-Scope", "alice"}}, body, "application/json");
    ASSERT_TRUE(forbidden);
    EXPECT_EQ(forbidden->status, 403);

    auto forwarded = c.Post("/infill", httplib::Headers{{"Authorization", "Bearer gw-key"}, {"X-OPCA-Scope", "alice"}}, body, "application/json");
    ASSERT_TRUE(forwarded);
    EXPECT_EQ(forwarded->status, 200);

    auto bad_scope = c.Post("/infill", httplib::Headers{{"Authorization", "Bearer gw-key"}, {"X-OPCA-Scope", "a b"}}, body, "application/json");
    ASSERT_TRUE(bad_scope);
    EXPECT_EQ(bad_scope->status, 400);

    auto health = c.Get("/health");
    ASSERT_TRUE(health);
    EXPECT_EQ(health->status, 200) << "health checks need no key";
}

TEST(ServerLimits, OversizedBodyIs413) {
    TinyConfig tc;
    tc.embed = false;
    tc.server_toml = "max_body_bytes = 4096";
    Running srv(tc);
    httplib::Client c("127.0.0.1", srv.port);
    auto r = c.Post("/infill", json({{"input_prefix", std::string(10000, 'a')}}).dump(), "application/json");
    ASSERT_TRUE(r);
    EXPECT_EQ(r->status, 413);
}

TEST(ServerTls, MutualTls) {
    opca::testing::TempDir dir;
    const auto tls = opca::testing::make_tls_files(dir.path());
    TinyConfig tc;
    tc.embed = false;
    tc.server_toml = "[server.tls]\nenabled = true\ncert_file = \"" + tls.server_cert + "\"\nkey_file = \"" + tls.server_key +
                     "\"\nclient_ca_file = \"" + tls.ca_cert + "\"";
    Running srv(tc);
    const std::string url = "https://127.0.0.1:" + std::to_string(srv.port);

    httplib::Client with_cert(url, tls.client_cert, tls.client_key);
    with_cert.set_ca_cert_path(tls.ca_cert);
    with_cert.enable_server_certificate_verification(true);
    auto ok = with_cert.Get("/v1/models");
    ASSERT_TRUE(ok) << httplib::to_string(ok.error());
    EXPECT_EQ(ok->status, 200);

    httplib::Client without_cert(url);
    without_cert.set_ca_cert_path(tls.ca_cert);
    without_cert.enable_server_certificate_verification(true);
    auto refused = without_cert.Get("/v1/models");
    EXPECT_TRUE(!refused || refused->status != 200) << "a client without a certificate must be refused";

    httplib::Client plain("127.0.0.1", srv.port);
    auto cleartext = plain.Get("/health");
    EXPECT_TRUE(!cleartext || cleartext->status != 200) << "plain HTTP must not be served on the TLS port";
}

TEST(Protocol, DumpSurvivesInvalidUtf8) {
    EXPECT_NO_THROW(protocol::dump({{"content", std::string("ok \xC3\x28 \xFF")}}));
}

}  // namespace
