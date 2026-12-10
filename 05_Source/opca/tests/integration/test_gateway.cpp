// Gateway tests. Most use fake backends (in-process HTTP servers that answer like opca-inferd and
// record what they received) so failures can be staged; GatewayEndToEnd runs a real opca-inferd
// engine with the tiny model behind the gateway.

#include "opca/common/keys.hpp"
#include "opca/common/process.hpp"
#include "opca/common/sse.hpp"
#include "opca/gateway/gateway.hpp"
#include "opca/inferd/engine.hpp"
#include "opca/inferd/server.hpp"
#include "test_env.hpp"
#include "tls_certs.hpp"

#include <unistd.h>

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <gtest/gtest.h>

#include <atomic>
#include <sstream>
#include <thread>

namespace {

using namespace opca;
using namespace opca::gateway;
using json = nlohmann::json;
using namespace std::chrono_literals;
using opca::testing::TempDir;

// ---- fake backend ----

struct FakeBackend {
    std::string name;
    httplib::Server srv;
    std::thread thread;
    int port = 0;
    std::atomic<int> health_status{200};
    std::atomic<int> reply_status{200};
    std::atomic<int> stream_events{3};
    std::atomic<int> event_delay_ms{0};
    std::atomic<int> requests{0};
    std::atomic<bool> client_gone{false};
    std::mutex mutex;
    std::vector<httplib::Headers> headers;
    std::vector<std::string> bodies;

    explicit FakeBackend(std::string n) : name(std::move(n)) {
        srv.new_task_queue = [] { return new httplib::ThreadPool(8); };
        srv.Get("/health", [this](const httplib::Request&, httplib::Response& res) {
            res.status = health_status.load();
            res.set_content(res.status == 200 ? R"({"status":"ok"})" : R"({"status":"loading"})", "application/json");
        });
        srv.Get("/v1/models", [this](const httplib::Request&, httplib::Response& res) {
            res.set_content(json{{"object", "list"}, {"data", {{{"id", name}}}}}.dump(), "application/json");
        });
        for (const char* p : {"/v1/chat/completions", "/v1/completions", "/infill", "/v1/embeddings", "/v1/review"}) {
            srv.Post(p, [this](const httplib::Request& req, httplib::Response& res) { answer(req, res); });
        }
        port = srv.bind_to_any_port("127.0.0.1");
        thread = std::thread([this] { srv.listen_after_bind(); });
        for (int i = 0; i < 200 && !srv.is_running(); ++i) std::this_thread::sleep_for(5ms);
    }
    ~FakeBackend() {
        srv.stop();
        thread.join();
    }

    void answer(const httplib::Request& req, httplib::Response& res) {
        ++requests;
        {
            std::lock_guard lock(mutex);
            headers.push_back(req.headers);
            bodies.push_back(req.body);
        }
        if (reply_status != 200) {
            res.status = reply_status;
            if (reply_status == 503) res.set_header("Retry-After", "2");
            res.set_content(R"({"error":{"message":"busy","type":"server_busy"}})", "application/json");
            return;
        }
        const json body = json::parse(req.body);
        if (!body.value("stream", false)) {
            res.set_content(json{{"choices", {{{"text", "from " + name}}}},
                                 {"usage", {{"prompt_tokens", 11}, {"completion_tokens", 5}}}}
                                .dump(),
                            "application/json");
            return;
        }
        const int events = stream_events.load();
        const int delay = event_delay_ms.load();
        auto sent = std::make_shared<int>(0);
        res.set_chunked_content_provider("text/event-stream", [this, events, delay, sent](size_t, httplib::DataSink& sink) {
            if (*sent > 0 && delay > 0) std::this_thread::sleep_for(std::chrono::milliseconds(delay));
            std::string ev;
            if (*sent < events) {
                ev = sse_event(json{{"choices", {{{"delta", {{"content", "tok"}}}}}}}.dump());
            } else {
                ev = sse_event(json{{"choices", json::array()},
                                    {"usage", {{"prompt_tokens", 11}, {"completion_tokens", events}}}}
                                   .dump()) +
                     sse_event("[DONE]");
            }
            if (!sink.is_writable() || !sink.write(ev.data(), ev.size())) {
                client_gone = true;
                return false;
            }
            if (++*sent > events) sink.done();
            return true;
        });
    }

    httplib::Headers last_headers() {
        std::lock_guard lock(mutex);
        return headers.empty() ? httplib::Headers{} : headers.back();
    }
    std::string last_body() {
        std::lock_guard lock(mutex);
        return bodies.empty() ? std::string() : bodies.back();
    }
};

// ---- gateway under test ----

struct Users {
    std::string alice = generate_key();
    std::string bob = generate_key();
    std::string file_text() const { return key_file_line(alice, "alice", false) + "\n" + key_file_line(bob, "bob", false) + "\n"; }
};

struct BackendSpec {
    std::string name;
    int port;
    std::string roles = R"(["completion", "chat", "embed", "review"])";
    int tier = 0;
};

struct Options {
    std::string extra;           // appended to the TOML (limits, ...)
    bool content_log = false;    // --debug-log-content
    std::string server_section;  // replaces [server] and [server.tls]
    std::string auth_section;    // replaces [auth]
    std::string backend_key;     // the key the gateway presents to backends (random by default)
};

struct GatewayUnderTest {
    TempDir dir;
    Users users;
    std::string backend_key;
    Config cfg;
    metrics::Registry registry;
    std::unique_ptr<AuditLog> audit;
    std::unique_ptr<Router> router;
    std::unique_ptr<ContentLog> content;
    std::unique_ptr<Gateway> gw;
    std::thread thread;
    std::thread metrics_thread;
    int port = 0;
    int metrics_port = 0;

    explicit GatewayUnderTest(const std::vector<BackendSpec>& backends, const Options& o = {})
        : backend_key(o.backend_key.empty() ? generate_key() : o.backend_key) {
        const std::string& extra = o.extra;
        const std::string& server_section = o.server_section;
        const std::string& auth_section = o.auth_section;
        const bool content_log = o.content_log;
        opca::testing::write_file(dir.file("users.keys"), users.file_text());
        opca::testing::write_file(dir.file("backend.key"), backend_key + "\n");
        std::ostringstream t;
        t << (server_section.empty() ? "[server]\nhost = \"127.0.0.1\"\nport = 0\nallow_plaintext = true\n[server.tls]\nenabled = false\n"
                                     : server_section)
          << (auth_section.empty() ? "[auth]\nkey_file = \"users.keys\"\n" : auth_section)
          << "[audit]\npath = \"audit.jsonl\"\n"
          << "[health]\ninterval_ms = 100\ntimeout_ms = 500\nfailure_threshold = 2\n"
          << "[metrics]\nport = " << opca::testing::free_port() << "\n"
          << extra << "\n";
        for (const auto& b : backends) {
            t << "[[backends]]\nname = \"" << b.name << "\"\nurl = \"http://127.0.0.1:" << b.port << "\"\nroles = " << b.roles
              << "\ntier = " << b.tier << "\napi_key_file = \"backend.key\"\nconnect_timeout_ms = 300\n";
        }
        cfg = parse_config(t.str(), dir.path());
        audit = std::make_unique<AuditLog>(cfg.audit.path, cfg.audit.max_bytes, false);
        router = std::make_unique<Router>(cfg, registry);
        if (content_log) content = std::make_unique<ContentLog>(dir.file("content.jsonl"));
        gw = std::make_unique<Gateway>(cfg, registry, KeyStore::parse(users.file_text()), *audit, *router, content.get());
        port = gw->bind();
        metrics_port = gw->bind_metrics();
        router->check_now();
        thread = std::thread([this] { gw->serve(); });
        metrics_thread = std::thread([this] { gw->serve_metrics(); });
        std::this_thread::sleep_for(30ms);
    }
    ~GatewayUnderTest() {
        gw->stop();
        thread.join();
        metrics_thread.join();
        router->stop_health_checks();
    }

    httplib::Client client(const std::string& key) const {
        httplib::Client c("127.0.0.1", port);
        c.set_read_timeout(30, 0);
        if (!key.empty()) c.set_bearer_token_auth(key);
        return c;
    }
    httplib::Result post(const std::string& key, const std::string& path, const json& body) const {
        return client(key).Post(path, body.dump(), "application/json");
    }
    std::vector<json> audit_records() const {
        std::istringstream in(opca::testing::read_file(cfg.audit.path));
        std::vector<json> out;
        std::string line;
        while (std::getline(in, line)) out.push_back(json::parse(line));
        return out;
    }
    // Waits for the n-th audit record (streams are audited when they end, after the client has its bytes).
    json audit_record(size_t n) const {
        for (int i = 0; i < 200; ++i) {
            const auto r = audit_records();
            if (r.size() >= n) return r[n - 1];
            std::this_thread::sleep_for(10ms);
        }
        return json();
    }
};

const json kChat = {{"messages", {{{"role", "user"}, {"content", "hi"}}}}, {"max_tokens", 8}};

json with(json j, const std::string& k, const json& v) {
    j[k] = v;
    return j;
}

// ---- authentication and forwarding ----

TEST(Gateway, RequiresAValidKeyAndAuditsRefusals) {
    FakeBackend be("gpu0");
    GatewayUnderTest g({{"gpu0", be.port}});
    auto none = g.post("", "/v1/chat/completions", kChat);
    ASSERT_TRUE(none);
    EXPECT_EQ(none->status, 401);
    EXPECT_EQ(none->get_header_value("WWW-Authenticate"), "Bearer");
    auto wrong = g.post("opca_not-a-key", "/v1/chat/completions", kChat);
    ASSERT_TRUE(wrong);
    EXPECT_EQ(wrong->status, 401);
    EXPECT_EQ(be.requests.load(), 0);
    auto ok = g.post(g.users.alice, "/v1/chat/completions", kChat);
    ASSERT_TRUE(ok);
    EXPECT_EQ(ok->status, 200) << ok->body;
    EXPECT_EQ(ok->get_header_value("X-OPCA-Backend"), "gpu0");
    EXPECT_EQ(ok->get_header_value("X-Request-Id").size(), 32u);

    const auto recs = g.audit_records();
    ASSERT_EQ(recs.size(), 3u);
    EXPECT_EQ(recs[0]["status"], 401);
    EXPECT_EQ(recs[0]["reason"], "auth:key");
    EXPECT_EQ(recs[0]["user"], "");
    EXPECT_EQ(recs[2]["user"], "alice");
    EXPECT_EQ(recs[2]["status"], 200);
    EXPECT_EQ(recs[2]["prompt_tokens"], 11);
    EXPECT_EQ(recs[2]["completion_tokens"], 5);
    EXPECT_EQ(recs[2]["backend"], "gpu0");
    EXPECT_EQ(recs[2]["request_id"], ok->get_header_value("X-Request-Id"));
    EXPECT_TRUE(verify_audit({g.cfg.audit.path}).ok);
}

TEST(Gateway, ForwardsTheServiceKeyAndTheUserScopeNeverTheUserKey) {
    FakeBackend be("gpu0");
    GatewayUnderTest g({{"gpu0", be.port}});
    httplib::Headers h{{"X-OPCA-Priority", "background"}, {"X-OPCA-Scope", "mallory"}, {"Cookie", "c=1"}};
    auto r = g.client(g.users.bob).Post("/v1/chat/completions", h, kChat.dump(), "application/json");
    ASSERT_TRUE(r);
    ASSERT_EQ(r->status, 200);
    const auto seen = be.last_headers();
    auto get = [&](const char* k) {
        const auto it = seen.find(k);
        return it == seen.end() ? std::string("<absent>") : it->second;
    };
    EXPECT_EQ(get("Authorization"), "Bearer " + g.backend_key);
    EXPECT_EQ(get("X-OPCA-Scope"), "bob");  // the gateway's, not the client's
    EXPECT_EQ(seen.count("X-OPCA-Scope"), 1u);
    EXPECT_EQ(get("X-OPCA-Priority"), "background");
    EXPECT_EQ(get("Cookie"), "<absent>");
    EXPECT_EQ(get("X-Request-Id"), r->get_header_value("X-Request-Id"));
}

TEST(Gateway, ReloadedKeysTakeEffectImmediately) {
    FakeBackend be("gpu0");
    GatewayUnderTest g({{"gpu0", be.port}});
    ASSERT_EQ(g.post(g.users.bob, "/v1/chat/completions", kChat)->status, 200);
    g.gw->reload_users(KeyStore::parse(key_file_line(g.users.alice, "alice", false) + "\n"));  // bob revoked
    EXPECT_EQ(g.post(g.users.bob, "/v1/chat/completions", kChat)->status, 401);
    EXPECT_EQ(g.post(g.users.alice, "/v1/chat/completions", kChat)->status, 200);
}

// ---- limits ----

TEST(Gateway, RateLimitsPerUserWithRetryAfter) {
    FakeBackend be("gpu0");
    GatewayUnderTest g({{"gpu0", be.port}}, {.extra = "[limits]\nrequests_per_minute = 2\n"});
    EXPECT_EQ(g.post(g.users.alice, "/v1/chat/completions", kChat)->status, 200);
    EXPECT_EQ(g.post(g.users.alice, "/v1/chat/completions", kChat)->status, 200);
    auto r = g.post(g.users.alice, "/v1/chat/completions", kChat);
    ASSERT_TRUE(r);
    EXPECT_EQ(r->status, 429);
    EXPECT_EQ(r->get_header_value("Retry-After"), "30");
    EXPECT_EQ(json::parse(r->body)["error"]["type"], "rate_limit_error");
    EXPECT_EQ(g.post(g.users.bob, "/v1/chat/completions", kChat)->status, 200);  // other users unaffected
    EXPECT_EQ(be.requests.load(), 3);
    EXPECT_EQ(g.audit_records()[2]["reason"], "rate_limited:requests");
}

TEST(Gateway, TokenBudgetIsChargedFromTheResponse) {
    FakeBackend be("gpu0");
    GatewayUnderTest g({{"gpu0", be.port}}, {.extra = "[limits]\ncompletion_tokens_per_minute = 4\n"});
    EXPECT_EQ(g.post(g.users.alice, "/v1/chat/completions", kChat)->status, 200);  // 5 tokens: 1 in debt
    auto r = g.post(g.users.alice, "/v1/chat/completions", kChat);
    ASSERT_TRUE(r);
    EXPECT_EQ(r->status, 429);
    EXPECT_NE(r->body.find("completion_tokens"), std::string::npos);
}

TEST(Gateway, ConcurrencyLimitCountsOpenStreams) {
    FakeBackend be("gpu0");
    be.stream_events = 6;
    be.event_delay_ms = 100;
    GatewayUnderTest g({{"gpu0", be.port}}, {.extra = "[limits]\nmax_concurrent = 1\n"});
    std::thread first([&] {
        auto r = g.post(g.users.alice, "/v1/chat/completions", with(kChat, "stream", true));
        EXPECT_TRUE(r && r->status == 200);
    });
    std::this_thread::sleep_for(150ms);
    auto second = g.post(g.users.alice, "/v1/chat/completions", kChat);
    ASSERT_TRUE(second);
    EXPECT_EQ(second->status, 429);
    EXPECT_NE(second->body.find("concurrency"), std::string::npos);
    first.join();
    std::this_thread::sleep_for(50ms);
    EXPECT_EQ(g.post(g.users.alice, "/v1/chat/completions", kChat)->status, 200);
}

TEST(Gateway, ClampsGenerationLengthAndRejectsBadBodies) {
    FakeBackend be("gpu0");
    GatewayUnderTest g({{"gpu0", be.port}}, {.extra = "[limits]\nmax_tokens_per_request = 64\n"});
    ASSERT_EQ(g.post(g.users.alice, "/v1/chat/completions", with(kChat, "max_tokens", 100000))->status, 200);
    EXPECT_EQ(json::parse(be.last_body())["max_tokens"], 64);
    ASSERT_EQ(g.post(g.users.alice, "/infill", {{"input_prefix", "a"}, {"n_predict", -1}})->status, 200);
    EXPECT_EQ(json::parse(be.last_body())["n_predict"], 64);
    ASSERT_EQ(g.post(g.users.alice, "/v1/chat/completions", with(kChat, "max_tokens", 10))->status, 200);
    EXPECT_EQ(json::parse(be.last_body())["max_tokens"], 10);

    auto bad = g.client(g.users.alice).Post("/v1/chat/completions", "{not json", "application/json");
    ASSERT_TRUE(bad);
    EXPECT_EQ(bad->status, 400);
    auto arr = g.client(g.users.alice).Post("/v1/chat/completions", "[1]", "application/json");
    EXPECT_EQ(arr->status, 400);
    EXPECT_EQ(be.requests.load(), 3);
}

TEST(Gateway, OversizedBodiesAreRefusedAndAudited) {
    FakeBackend be("gpu0");
    GatewayUnderTest g({{"gpu0", be.port}},
                       {.server_section = "[server]\nhost = \"127.0.0.1\"\nport = 0\nallow_plaintext = true\nmax_body_bytes = 4096\n"
                                          "[server.tls]\nenabled = false\n"});
    const std::string big(8192, 'x');
    auto r = g.post(g.users.alice, "/v1/chat/completions", with(kChat, "pad", big));
    ASSERT_TRUE(r);
    EXPECT_EQ(r->status, 413);
    EXPECT_EQ(be.requests.load(), 0);
    const auto rec = g.audit_record(1);
    EXPECT_EQ(rec["reason"], "body_too_large");
    EXPECT_EQ(rec["status"], 413);
}

// ---- routing and degradation ----

TEST(Gateway, FailsOverToTheFallbackTierWhenThePrimaryIsDown) {
    FakeBackend cpu("cpu");
    const int dead_port = opca::testing::free_port();  // nothing listens here
    GatewayUnderTest g({{"gpu0", dead_port, R"(["completion","chat"])", 0}, {"cpu", cpu.port, R"(["completion","chat"])", 1}});
    // The start-up health check already found gpu0 down; force it back to unknown to exercise
    // the request-time failover path too.
    g.router->all()[0]->mark(BackendState::Unknown);
    auto r = g.post(g.users.alice, "/v1/completions", {{"prompt", "x"}, {"max_tokens", 4}});
    ASSERT_TRUE(r);
    EXPECT_EQ(r->status, 200) << r->body;
    EXPECT_EQ(r->get_header_value("X-OPCA-Backend"), "cpu");
    EXPECT_EQ(r->get_header_value("X-OPCA-Degraded"), "true");
    EXPECT_EQ(g.router->all()[0]->state(), BackendState::Down);  // circuit open
    const auto rec = g.audit_record(1);
    EXPECT_EQ(rec["degraded"], true);
    EXPECT_EQ(rec["backend"], "cpu");

    auto h = g.client("").Get("/health");
    ASSERT_TRUE(h);
    EXPECT_EQ(h->status, 200);
    EXPECT_EQ(json::parse(h->body)["status"], "degraded");
    EXPECT_EQ(json::parse(h->body)["roles"]["completion"], "degraded");
}

TEST(Gateway, SpillsOverWhenAPrimaryIsBusy) {
    FakeBackend gpu("gpu0");
    FakeBackend cpu("cpu");
    gpu.reply_status = 503;
    GatewayUnderTest g({{"gpu0", gpu.port, R"(["chat"])", 0}, {"cpu", cpu.port, R"(["chat"])", 1}});
    auto r = g.post(g.users.alice, "/v1/chat/completions", kChat);
    ASSERT_TRUE(r);
    EXPECT_EQ(r->status, 200);
    EXPECT_EQ(r->get_header_value("X-OPCA-Backend"), "cpu");
    EXPECT_EQ(gpu.requests.load(), 1);
    EXPECT_EQ(g.router->all()[0]->state(), BackendState::Healthy);  // busy is not broken
}

TEST(Gateway, BusyWithNowhereToGoPassesThe503Through) {
    FakeBackend gpu("gpu0");
    gpu.reply_status = 503;
    GatewayUnderTest g({{"gpu0", gpu.port}});
    auto r = g.post(g.users.alice, "/v1/chat/completions", kChat);
    ASSERT_TRUE(r);
    EXPECT_EQ(r->status, 503);
    EXPECT_EQ(r->get_header_value("Retry-After"), "2");
}

TEST(Gateway, NoBackendMeans503WithARoleSpecificRetryAfter) {
    const int dead = opca::testing::free_port();
    GatewayUnderTest g({{"gpu0", dead}});
    ASSERT_EQ(g.router->all()[0]->state(), BackendState::Down);
    auto c = g.post(g.users.alice, "/v1/completions", {{"prompt", "x"}});
    ASSERT_TRUE(c);
    EXPECT_EQ(c->status, 503);
    EXPECT_EQ(c->get_header_value("Retry-After"), "1");
    auto chat = g.post(g.users.alice, "/v1/chat/completions", kChat);
    EXPECT_EQ(chat->status, 503);
    EXPECT_EQ(chat->get_header_value("Retry-After"), "10");
    auto h = g.client("").Get("/health");
    EXPECT_EQ(h->status, 503);
    EXPECT_EQ(json::parse(h->body)["status"], "unavailable");
    EXPECT_EQ(g.audit_record(1)["reason"], "no_backend");
}

TEST(Gateway, HealthChecksTrackLoadingAndRecovery) {
    FakeBackend be("gpu0");
    be.health_status = 503;  // models loading
    GatewayUnderTest g({{"gpu0", be.port}});
    EXPECT_EQ(g.router->all()[0]->state(), BackendState::Loading);
    EXPECT_EQ(g.post(g.users.alice, "/v1/chat/completions", kChat)->status, 503);
    g.router->start_health_checks();
    be.health_status = 200;
    for (int i = 0; i < 100 && g.router->all()[0]->state() != BackendState::Healthy; ++i) std::this_thread::sleep_for(20ms);
    EXPECT_EQ(g.router->all()[0]->state(), BackendState::Healthy);
    EXPECT_EQ(g.post(g.users.alice, "/v1/chat/completions", kChat)->status, 200);

    auto m = httplib::Client("127.0.0.1", g.metrics_port).Get("/health");  // detailed, internal listener
    ASSERT_TRUE(m);
    EXPECT_EQ(json::parse(m->body)["backends"][0]["state"], "healthy");
}

TEST(Gateway, ModelsAreMergedFromHealthyBackends) {
    FakeBackend a("model-a");
    FakeBackend b("model-b");
    GatewayUnderTest g({{"a", a.port, R"(["completion"])"}, {"b", b.port, R"(["chat"])"}});
    auto r = g.client(g.users.alice).Get("/v1/models");
    ASSERT_TRUE(r);
    ASSERT_EQ(r->status, 200);
    const auto data = json::parse(r->body)["data"];
    ASSERT_EQ(data.size(), 2u);
    EXPECT_EQ(data[0]["id"], "model-a");
    EXPECT_EQ(g.client("").Get("/v1/models")->status, 401);
}

// ---- streaming ----

TEST(Gateway, StreamsEventsAndAuditsTokenCounts) {
    FakeBackend be("gpu0");
    be.stream_events = 4;
    GatewayUnderTest g({{"gpu0", be.port}});
    auto r = g.post(g.users.alice, "/v1/chat/completions", with(kChat, "stream", true));
    ASSERT_TRUE(r);
    ASSERT_EQ(r->status, 200);
    EXPECT_EQ(r->get_header_value("Content-Type"), "text/event-stream");
    int tokens = 0;
    bool done = false;
    SseParser p;
    p.feed(r->body, [&](const std::string& d) {
        if (d == "[DONE]") done = true;
        else if (d.find("\"content\":\"tok\"") != std::string::npos) ++tokens;
    });
    EXPECT_EQ(tokens, 4);
    EXPECT_TRUE(done);
    const auto rec = g.audit_record(1);
    EXPECT_EQ(rec["stream"], true);
    EXPECT_EQ(rec["completion_tokens"], 4);
    EXPECT_EQ(rec["prompt_tokens"], 11);
    EXPECT_GE(rec["ttft_ms"].get<double>(), 0.0);
}

TEST(Gateway, ClientDisconnectCancelsTheUpstreamRequest) {
    FakeBackend be("gpu0");
    be.stream_events = 400;
    be.event_delay_ms = 20;  // an 8 s stream: finishing well before that means the cancel worked
    GatewayUnderTest g({{"gpu0", be.port}});
    const auto start = std::chrono::steady_clock::now();
    httplib::Request req;
    req.method = "POST";
    req.path = "/v1/chat/completions";
    req.body = with(kChat, "stream", true).dump();
    req.set_header("Content-Type", "application/json");
    req.set_header("Authorization", "Bearer " + g.users.alice);
    int chunks = 0;
    req.content_receiver = [&](const char*, size_t, size_t, size_t) { return ++chunks < 3; };  // hang up early
    auto c = g.client("");
    c.send(req);
    // Generous limits: the full test suite runs in parallel on small machines, where thread scheduling
    // can delay the cancel by a second or more (it once missed a 2.5 s limit there).
    for (int i = 0; i < 500 && !be.client_gone.load(); ++i) std::this_thread::sleep_for(10ms);
    EXPECT_TRUE(be.client_gone.load()) << "the backend never saw the cancel";
    EXPECT_LT(std::chrono::steady_clock::now() - start, 6000ms);
    const auto rec = g.audit_record(1);
    EXPECT_EQ(rec["status"], 499);
    EXPECT_EQ(g.gw->limiter().in_flight("alice"), 0);
}

TEST(Gateway, BackendDyingMidStreamEndsWithAnErrorEvent) {
    auto be = std::make_unique<FakeBackend>("gpu0");
    be->stream_events = 100;
    be->event_delay_ms = 20;
    GatewayUnderTest g({{"gpu0", be->port}});
    std::thread killer([&] {
        std::this_thread::sleep_for(200ms);
        be->srv.stop();
    });
    auto r = g.post(g.users.alice, "/v1/chat/completions", with(kChat, "stream", true));
    killer.join();
    ASSERT_TRUE(r);
    EXPECT_EQ(r->status, 200);  // already committed
    EXPECT_NE(r->body.find("the backend connection was lost"), std::string::npos);
    EXPECT_EQ(g.audit_record(1)["status"], 502);
}

// ---- content never reaches the logs ----

TEST(Gateway, CodeNeverReachesTheAuditLogOrMetrics) {
    FakeBackend be("gpu0");
    GatewayUnderTest g({{"gpu0", be.port}});
    const std::string marker = "SECRET_SOURCE_MARKER_7f3a";
    json body = kChat;
    body["messages"][0]["content"] = "int main() { /* " + marker + " */ }";
    ASSERT_EQ(g.post(g.users.alice, "/v1/chat/completions", body)->status, 200);
    ASSERT_EQ(g.post(g.users.alice, "/v1/chat/completions", with(body, "stream", true))->status, 200);
    g.audit_record(2);
    EXPECT_EQ(opca::testing::read_file(g.cfg.audit.path).find(marker), std::string::npos);
    const auto metrics = httplib::Client("127.0.0.1", g.metrics_port).Get("/metrics");
    ASSERT_TRUE(metrics);
    EXPECT_EQ(metrics->body.find(marker), std::string::npos);
    EXPECT_NE(metrics->body.find("opca_gateway_requests_total{endpoint=\"chat\",status=\"200\",user=\"alice\"} 2"),
              std::string::npos)
        << metrics->body;
}

TEST(Gateway, DebugContentLogRecordsBodiesOnlyWhenEnabled) {
    FakeBackend be("gpu0");
    GatewayUnderTest g({{"gpu0", be.port}}, {.content_log = true});
    const std::string marker = "DEBUG_ONLY_MARKER_19c";
    json body = kChat;
    body["messages"][0]["content"] = marker;
    ASSERT_EQ(g.post(g.users.alice, "/v1/chat/completions", body)->status, 200);
    g.audit_record(1);
    const auto content = opca::testing::read_file(g.dir.file("content.jsonl"));
    EXPECT_NE(content.find(marker), std::string::npos);
    EXPECT_NE(content.find("from gpu0"), std::string::npos);
    EXPECT_EQ(opca::testing::read_file(g.cfg.audit.path).find(marker), std::string::npos);
}

// ---- TLS and client certificates ----

struct TlsSetup {
    TempDir dir;
    opca::testing::TlsFiles files;
    explicit TlsSetup(const std::string& cn) : files(opca::testing::make_tls_files(dir.path(), cn)) {}
    std::string server_section(bool client_ca) const {
        return "[server]\nhost = \"127.0.0.1\"\nport = 0\n[server.tls]\ncert_file = \"" + files.server_cert + "\"\nkey_file = \"" +
               files.server_key + "\"\n" + (client_ca ? "client_ca_file = \"" + files.ca_cert + "\"\n" : "");
    }
    std::unique_ptr<httplib::SSLClient> client(int port, bool with_cert) const {
        auto c = with_cert ? std::make_unique<httplib::SSLClient>("127.0.0.1", port, files.client_cert, files.client_key)
                           : std::make_unique<httplib::SSLClient>("127.0.0.1", port);
        c->set_ca_cert_path(files.ca_cert);
        c->enable_server_certificate_verification(true);
        c->set_read_timeout(30, 0);
        return c;
    }
};

TEST(GatewayTls, KeyAndCertMustBelongToTheSameUser) {
    FakeBackend be("gpu0");
    TlsSetup tls("alice");
    GatewayUnderTest g({{"gpu0", be.port}}, {.server_section = tls.server_section(true),
                                             .auth_section = "[auth]\nmode = \"key_and_cert\"\nkey_file = \"users.keys\"\n"});
    auto alice = tls.client(g.port, true);
    alice->set_bearer_token_auth(g.users.alice);
    auto ok = alice->Post("/v1/chat/completions", kChat.dump(), "application/json");
    ASSERT_TRUE(ok) << httplib::to_string(ok.error());
    EXPECT_EQ(ok->status, 200);
    EXPECT_EQ(json::parse(be.last_body())["max_tokens"], 8);

    auto stolen = tls.client(g.port, true);  // alice's certificate with bob's key
    stolen->set_bearer_token_auth(g.users.bob);
    auto r = stolen->Post("/v1/chat/completions", kChat.dump(), "application/json");
    ASSERT_TRUE(r);
    EXPECT_EQ(r->status, 403);

    auto no_cert = tls.client(g.port, false);  // the handshake itself fails
    no_cert->set_bearer_token_auth(g.users.alice);
    EXPECT_FALSE(no_cert->Post("/v1/chat/completions", kChat.dump(), "application/json"));
    EXPECT_EQ(g.audit_record(2)["reason"], "auth:mismatch");
}

TEST(GatewayTls, CertificateOnlyAndKeyOrCertificate) {
    FakeBackend be("gpu0");
    TlsSetup tls("carol");
    {
        GatewayUnderTest g({{"gpu0", be.port}}, {.server_section = tls.server_section(true), .auth_section = "[auth]\nmode = \"cert\"\n"});
        auto r = tls.client(g.port, true)->Post("/v1/chat/completions", kChat.dump(), "application/json");
        ASSERT_TRUE(r) << httplib::to_string(r.error());
        EXPECT_EQ(r->status, 200);
        EXPECT_EQ(g.audit_record(1)["user"], "carol");
        EXPECT_EQ(be.last_headers().find("X-OPCA-Scope")->second, "carol");
    }
    {
        GatewayUnderTest g({{"gpu0", be.port}}, {.server_section = tls.server_section(true),
                                                 .auth_section = "[auth]\nmode = \"key_or_cert\"\nkey_file = \"users.keys\"\n"});
        auto key_only = tls.client(g.port, false);
        key_only->set_bearer_token_auth(g.users.bob);
        auto a = key_only->Post("/v1/chat/completions", kChat.dump(), "application/json");
        ASSERT_TRUE(a) << httplib::to_string(a.error());
        EXPECT_EQ(a->status, 200);
        auto b = tls.client(g.port, true)->Post("/v1/chat/completions", kChat.dump(), "application/json");
        ASSERT_TRUE(b);
        EXPECT_EQ(b->status, 200);
        EXPECT_EQ(tls.client(g.port, false)->Post("/v1/chat/completions", kChat.dump(), "application/json")->status, 401);
        EXPECT_EQ(g.audit_record(1)["user"], "bob");
        EXPECT_EQ(g.audit_record(2)["user"], "carol");
    }
}

// ---- end to end with opca-inferd ----

TEST(GatewayEndToEnd, RealInferenceServiceBehindTheGateway) {
    // opca-inferd with the tiny models, accepting only the gateway's forward-scope key.
    const std::string service_key = generate_key();
    const inferd::Config icfg = inferd::parse_config(opca::testing::tiny_config_toml({}));
    metrics::Registry ireg;
    inferd::Engine engine(icfg, ireg);
    engine.load();
    engine.start();
    inferd::Server server(icfg, engine, ireg, KeyStore::parse(key_file_line(service_key, "gateway", true) + "\n"));
    const int iport = server.bind();
    std::thread ithread([&] { server.serve(); });

    {
        GatewayUnderTest g({{"inferd", iport, R"(["completion","chat","embed"])"}}, {.backend_key = service_key});

        auto infill = g.post(g.users.alice, "/infill",
                             {{"input_prefix", "def f(x):\n    "}, {"input_suffix", "\n"}, {"n_predict", 6}, {"ignore_eos", true}});
        ASSERT_TRUE(infill);
        ASSERT_EQ(infill->status, 200) << infill->body;
        EXPECT_EQ(json::parse(infill->body)["tokens_predicted"], 6);

        auto chat = g.post(g.users.bob, "/v1/chat/completions",
                           {{"messages", {{{"role", "user"}, {"content", "hello"}}}}, {"max_tokens", 5}, {"stream", true},
                            {"ignore_eos", true}});
        ASSERT_TRUE(chat);
        ASSERT_EQ(chat->status, 200);
        EXPECT_NE(chat->body.find("[DONE]"), std::string::npos);

        auto emb = g.post(g.users.alice, "/v1/embeddings", {{"input", "int x = 1;"}});
        ASSERT_TRUE(emb);
        ASSERT_EQ(emb->status, 200) << emb->body;
        EXPECT_GT(json::parse(emb->body)["data"][0]["embedding"].size(), 0u);

        const auto infill_rec = g.audit_record(1);
        EXPECT_EQ(infill_rec["completion_tokens"], 6);
        EXPECT_GT(infill_rec["prompt_tokens"].get<int>(), 0);
        const auto chat_rec = g.audit_record(2);
        EXPECT_EQ(chat_rec["user"], "bob");
        EXPECT_EQ(chat_rec["completion_tokens"], 5);
        EXPECT_GT(g.audit_record(3)["prompt_tokens"].get<int>(), 0);
        EXPECT_TRUE(verify_audit({g.cfg.audit.path}).ok);
    }
    server.stop();
    ithread.join();
    engine.stop();
}

// ---- IDE clients: the exact requests llama.vscode and Continue send, over TLS with a key or a certificate ----

TEST(IdeClients, LlamaVscodeAndContinueAgainstTheTlsGateway) {
    const std::string service_key = generate_key();
    const inferd::Config icfg = inferd::parse_config(opca::testing::tiny_config_toml({}));
    metrics::Registry ireg;
    inferd::Engine engine(icfg, ireg);
    engine.load();
    engine.start();
    inferd::Server server(icfg, engine, ireg, KeyStore::parse(key_file_line(service_key, "gateway", true) + "\n"));
    const int iport = server.bind();
    std::thread ithread([&] { server.serve(); });
    {
        TlsSetup tls("carol");  // carol has a client certificate, alice and bob have keys
        GatewayUnderTest g({{"inferd", iport, R"(["completion","chat","embed"])"}},
                           {.server_section = tls.server_section(true),
                            .auth_section = "[auth]\nmode = \"key_or_cert\"\nkey_file = \"users.keys\"\n",
                            .backend_key = service_key});
        auto with_key = [&](const std::string& key) {
            auto c = tls.client(g.port, false);
            c->set_bearer_token_auth(key);
            return c;
        };

        // llama.vscode (llama-vscode.endpoint = https://host:port, llama-vscode.api_key = <key>): the ring-buffer
        // warm-up request (n_predict 0), then a completion. Chunks carry a `time` field the server ignores.
        const json ring = json::array({{{"text", "def area(r):\n    return 3.14159 * r * r\n"}, {"time", 1764300000}, {"filename", "geo.py"}}});
        // (llama.vscode createRequestPayload: id_slot and n_cmpl are llama-server scheduling hints opca ignores;
        // the extension accepts the single-object answer.)
        const json warm = {{"id_slot", 0}, {"input_prefix", ""}, {"input_suffix", ""}, {"input_extra", ring}, {"prompt", ""},
                           {"n_predict", 0}, {"samplers", json::array()}, {"cache_prompt", true}, {"t_max_prompt_ms", 500},
                           {"t_max_predict_ms", 1}};
        auto w = with_key(g.users.alice)->Post("/infill", warm.dump(), "application/json");
        ASSERT_TRUE(w) << httplib::to_string(w.error());
        ASSERT_EQ(w->status, 200) << w->body;
        EXPECT_EQ(json::parse(w->body)["tokens_predicted"], 0);

        json comp = warm;
        comp["input_prefix"] = "import geo\n\ndef main():\n    ";
        comp["input_suffix"] = "\n";
        comp["prompt"] = "x = ";
        comp["n_cmpl"] = 3;
        comp["model"] = "qwen2.5-coder-1.5b";
        comp["n_predict"] = 16;
        comp["top_k"] = 40;
        comp["top_p"] = 0.99;
        comp["stream"] = false;
        comp["samplers"] = {"top_k", "top_p", "infill"};
        comp["n_indent"] = 4;
        comp["t_max_predict_ms"] = 500;
        comp["ignore_eos"] = true;  // the tiny test model; real clients leave it out
        auto v = with_key(g.users.alice)->Post("/infill", comp.dump(), "application/json");
        ASSERT_TRUE(v);
        ASSERT_EQ(v->status, 200) << v->body;
        const auto vj = json::parse(v->body);
        EXPECT_TRUE(vj["content"].is_string());
        EXPECT_GT(vj["tokens_predicted"].get<int>(), 0);

        // Continue autocomplete (provider llama.cpp, apiBase https://host:port/): POST <apiBase>completion with the
        // Qwen FIM template filled in by the extension and its stop list.
        const json cont = {{"prompt", "<|fim_prefix|>import geo\n\ndef main():\n    <|fim_suffix|>\n<|fim_middle|>"},
                           {"stream", true},
                           {"n_predict", 8},
                           {"temperature", 0.01},
                           {"stop", {"<|endoftext|>", "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>", "<|fim_pad|>", "<|repo_name|>",
                                     "<|file_sep|>", "<|im_start|>", "<|im_end|>", "/src/", "#- coding: utf-8", "```"}},
                           {"ignore_eos", true}};
        auto c = with_key(g.users.bob)->Post("/completion", cont.dump(), "application/json");
        ASSERT_TRUE(c);
        ASSERT_EQ(c->status, 200) << c->body;
        EXPECT_EQ(c->get_header_value("Content-Type"), "text/event-stream");
        EXPECT_NE(c->body.find("\"stop\":true"), std::string::npos);

        // Continue chat (provider openai, apiBase https://host:port/v1) with the client certificate instead of a key.
        const json chat = {{"model", "qwen2.5-coder-7b-instruct"},
                           {"messages", {{{"role", "system"}, {"content", "You are a coding assistant."}}, {{"role", "user"}, {"content", "hi"}}}},
                           {"max_tokens", 6},
                           {"stream", true},
                           {"ignore_eos", true}};
        auto ch = tls.client(g.port, true)->Post("/v1/chat/completions", chat.dump(), "application/json");
        ASSERT_TRUE(ch);
        ASSERT_EQ(ch->status, 200) << ch->body;
        EXPECT_NE(ch->body.find("[DONE]"), std::string::npos);
        auto models = tls.client(g.port, true)->Get("/v1/models");
        ASSERT_TRUE(models);
        EXPECT_EQ(models->status, 200);

        // Neither key nor certificate: refused.
        EXPECT_EQ(tls.client(g.port, false)->Post("/completion", cont.dump(), "application/json")->status, 401);

        EXPECT_EQ(g.audit_record(1)["user"], "alice");
        EXPECT_EQ(g.audit_record(2)["completion_tokens"], vj["tokens_predicted"]);
        EXPECT_EQ(g.audit_record(3)["user"], "bob");
        EXPECT_EQ(g.audit_record(3)["endpoint"], "completion");
        EXPECT_GT(g.audit_record(3)["completion_tokens"].get<int>(), 0);
        EXPECT_EQ(g.audit_record(4)["user"], "carol");
        EXPECT_TRUE(verify_audit({g.cfg.audit.path}).ok);
    }
    server.stop();
    ithread.join();
    engine.stop();
}

// The workstation check script (ide/check/opca-check.sh) against a live TLS gateway, in both
// credential setups the IDE guide recommends.
TEST(IdeClients, WorkstationCheckScriptPassesAgainstTheGateway) {
    const char* bash = "/bin/bash";
    const char* curl = "/usr/bin/curl";
    if (::access(bash, X_OK) != 0 || ::access(curl, X_OK) != 0) GTEST_SKIP() << "needs bash and curl";
    const std::string script = std::string(OPCA_SOURCE_DIR) + "/ide/check/opca-check.sh";

    const std::string service_key = generate_key();
    const inferd::Config icfg = inferd::parse_config(opca::testing::tiny_config_toml({}));
    metrics::Registry ireg;
    inferd::Engine engine(icfg, ireg);
    engine.load();
    engine.start();
    inferd::Server server(icfg, engine, ireg, KeyStore::parse(key_file_line(service_key, "gateway", true) + "\n"));
    const int iport = server.bind();
    std::thread ithread([&] { server.serve(); });

    TlsSetup tls("alice");
    const auto run_check = [&](const GatewayUnderTest& g, const std::vector<std::string>& extra) {
        const std::string key_file = g.dir.file("alice.key");
        opca::testing::write_file(key_file, g.users.alice + "\n");
        std::vector<std::string> argv = {bash, script, "--url", "https://127.0.0.1:" + std::to_string(g.port), "--ca", tls.files.ca_cert,
                                         "--key-file", key_file, "--runs", "2"};
        argv.insert(argv.end(), extra.begin(), extra.end());
        opca::proc::Options o;
        o.no_network = false;
        o.timeout_ms = 120000;
        o.env = {"PATH=/usr/bin:/bin", "HOME=" + g.dir.path(), "LC_ALL=C"};
        return opca::proc::run(argv, o);
    };
    {
        GatewayUnderTest g({{"inferd", iport, R"(["completion","chat","embed"])"}},
                           {.server_section = tls.server_section(true),
                            .auth_section = "[auth]\nmode = \"key_or_cert\"\nkey_file = \"users.keys\"\n",
                            .backend_key = service_key});
        const auto r = run_check(g, {});
        EXPECT_EQ(r.exit_code, 0) << r.out << r.err;
        EXPECT_NE(r.out.find("PASS  llama.vscode inline completion"), std::string::npos) << r.out;
        EXPECT_NE(r.out.find("PASS  Continue autocomplete"), std::string::npos) << r.out;
        EXPECT_NE(r.out.find("PASS  unauthenticated request refused (401)"), std::string::npos) << r.out;
        EXPECT_EQ(r.out.find(g.users.alice), std::string::npos);  // the key is never printed
    }
    {
        GatewayUnderTest g({{"inferd", iport, R"(["completion","chat","embed"])"}},
                           {.server_section = tls.server_section(true),
                            .auth_section = "[auth]\nmode = \"key_and_cert\"\nkey_file = \"users.keys\"\n",
                            .backend_key = service_key});
        const auto with_cert = run_check(g, {"--cert", tls.files.client_cert, "--cert-key", tls.files.client_key});
        EXPECT_EQ(with_cert.exit_code, 0) << with_cert.out << with_cert.err;
        EXPECT_NE(with_cert.out.find("refused at the TLS handshake"), std::string::npos) << with_cert.out;
        const auto without = run_check(g, {});  // a key alone is not enough in this mode
        EXPECT_NE(without.exit_code, 0) << without.out;
    }
    server.stop();
    ithread.join();
    engine.stop();
}

}  // namespace
