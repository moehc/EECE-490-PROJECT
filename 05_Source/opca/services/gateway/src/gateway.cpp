#include "opca/gateway/gateway.hpp"

#include "opca/common/log.hpp"
#include "opca/gateway/proxy.hpp"

#include <httplib.h>
#include <nlohmann/json.hpp>
#include <openssl/ssl.h>

#include <fcntl.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstring>
#include <random>
#include <set>

namespace opca::gateway {

namespace {

using json = nlohmann::json;
using Clock = std::chrono::steady_clock;

constexpr auto kPoll = std::chrono::milliseconds(50);
constexpr size_t kMaxUpstreamBuffer = 16u << 20;  // a backend may not make the gateway buffer more than this
constexpr size_t kContentLogCap = 1u << 20;

double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

std::string new_request_id() {
    thread_local std::mt19937_64 rng{std::random_device{}()};
    char buf[33];
    std::snprintf(buf, sizeof buf, "%016llx%016llx", static_cast<unsigned long long>(rng()),
                  static_cast<unsigned long long>(rng()));
    return buf;
}

std::string error_body(const std::string& message, const std::string& type) {
    return json{{"error", {{"message", message}, {"type", type}, {"param", nullptr}, {"code", nullptr}}}}.dump();
}

const char* error_type_for(int status) {
    switch (status) {
        case 400: return "invalid_request_error";
        case 401: return "authentication_error";
        case 403: return "permission_error";
        case 404: return "not_found_error";
        case 405: return "invalid_request_error";
        case 413: return "request_too_large";
        case 429: return "rate_limit_error";
        case 503: return "server_busy";
        case 504: return "timeout";
        default: return status >= 500 ? "server_error" : "invalid_request_error";
    }
}

void send_error(httplib::Response& res, int status, const std::string& message) {
    res.status = status;
    res.set_content(error_body(message, error_type_for(status)), "application/json");
}

struct Route {
    const char* name;
    Role role;
};

// Fields that bound the number of generated tokens, in the spellings the supported clients use.
constexpr const char* kTokenFields[] = {"max_tokens", "max_completion_tokens", "n_predict"};

}  // namespace

// ---- ContentLog ----

ContentLog::ContentLog(const std::string& path) {
    fd_ = ::open(path.c_str(), O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0600);
    if (fd_ < 0) throw std::runtime_error("cannot open content log " + path + ": " + std::strerror(errno));
}

ContentLog::~ContentLog() {
    if (fd_ >= 0) ::close(fd_);
}

void ContentLog::write(const std::string& request_id, const std::string& user, const std::string& endpoint,
                       const std::string& request_body, const std::string& response_body) {
    const json j = {{"request_id", request_id},
                    {"user", user},
                    {"endpoint", endpoint},
                    {"request", request_body.substr(0, kContentLogCap)},
                    {"response", response_body.substr(0, kContentLogCap)}};
    const std::string line = j.dump(-1, ' ', false, json::error_handler_t::replace) + "\n";
    std::lock_guard lock(mutex_);
    size_t off = 0;
    while (off < line.size()) {
        const ssize_t n = ::write(fd_, line.data() + off, line.size() - off);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return;
        }
        off += static_cast<size_t>(n);
    }
}

// ---- Gateway ----

struct Gateway::Impl {
    const Config& cfg;
    metrics::Registry& metrics;
    std::shared_ptr<const KeyStore> users;  // swapped on reload (SIGHUP)
    std::mutex users_mutex;
    AuditLog& audit;
    Router& router;
    ContentLog* content_log;
    Limiter limiter;
    std::unique_ptr<httplib::Server> http;
    std::unique_ptr<httplib::Server> metrics_http;
    std::atomic<bool> audit_ok{true};

    Impl(const Config& c, metrics::Registry& m, KeyStore k, AuditLog& a, Router& r, ContentLog* cl)
        : cfg(c), metrics(m), users(std::make_shared<const KeyStore>(std::move(k))), audit(a), router(r), content_log(cl), limiter(c) {
        http = make_server();
        configure();
        if (cfg.metrics.port > 0) {
            metrics_http = std::make_unique<httplib::Server>();
            configure_metrics();
        }
    }

    // ---- TLS ----

    std::unique_ptr<httplib::Server> make_server() {
        const auto& tls = cfg.server.tls;
        if (!tls.enabled) return std::make_unique<httplib::Server>();
        const AuthMode mode = cfg.auth.mode;
        auto ssl = std::make_unique<httplib::SSLServer>([&tls, mode](httplib::tls::ctx_t ctx) {
            auto* ssl_ctx = static_cast<SSL_CTX*>(ctx);
            SSL_CTX_set_min_proto_version(ssl_ctx, TLS1_2_VERSION);
            if (!httplib::tls::set_server_cert_file(ctx, tls.cert_file.c_str(), tls.key_file.c_str(), nullptr)) return false;
            if (!tls.client_ca_file.empty()) {
                if (!httplib::tls::set_client_ca_file(ctx, tls.client_ca_file.c_str(), nullptr)) return false;
                if (mode == AuthMode::KeyOrCert || mode == AuthMode::Key) {
                    // Ask for a certificate and verify it if one is sent, but let key-only clients in.
                    SSL_CTX_set_verify(ssl_ctx, SSL_VERIFY_PEER, nullptr);
                } else {
                    httplib::tls::set_verify_client(ctx, true);  // no valid certificate, no handshake
                }
            }
            return true;
        });
        if (!ssl->is_valid()) {
            throw std::runtime_error("TLS setup failed: check server.tls cert_file, key_file and client_ca_file");
        }
        return ssl;
    }

    // ---- bookkeeping ----

    void count(const AuditRecord& rec) {
        metrics
            .counter("opca_gateway_requests_total", "Requests by endpoint, status and user",
                     {{"endpoint", rec.endpoint}, {"status", std::to_string(rec.status)}, {"user", rec.user.empty() ? "-" : rec.user}})
            .inc();
        metrics
            .histogram("opca_gateway_request_seconds", "Request latency at the gateway (to the last byte for streams)",
                       metrics::Registry::latency_buckets_seconds(), {{"endpoint", rec.endpoint}})
            .observe(rec.latency_ms / 1000.0);
        if (rec.ttft_ms >= 0) {
            metrics
                .histogram("opca_gateway_ttft_seconds", "Time to the first streamed byte at the gateway",
                           metrics::Registry::latency_buckets_seconds(), {{"endpoint", rec.endpoint}})
                .observe(rec.ttft_ms / 1000.0);
        }
        if (!rec.user.empty()) {
            if (rec.prompt_tokens > 0) {
                metrics.counter("opca_gateway_tokens_total", "Tokens by user and kind", {{"user", rec.user}, {"kind", "prompt"}})
                    .inc(rec.prompt_tokens);
            }
            if (rec.completion_tokens > 0) {
                metrics
                    .counter("opca_gateway_tokens_total", "Tokens by user and kind", {{"user", rec.user}, {"kind", "completion"}})
                    .inc(rec.completion_tokens);
            }
        }
    }

    void finish(AuditRecord& rec, Clock::time_point start) {
        rec.latency_ms = ms_since(start);
        try {
            audit.write(rec);
        } catch (const std::exception& e) {
            if (audit_ok.exchange(false)) {
                OPCA_LOG_ERROR("audit", "%s; refusing new requests until the audit log is writable again", e.what());
            }
            metrics.counter("opca_gateway_audit_failures_total", "Audit records that could not be written").inc();
        }
        count(rec);
    }

    void reject(AuditRecord& rec, const std::string& reason) {
        metrics
            .counter("opca_gateway_rejections_total", "Requests refused by the gateway",
                     {{"user", rec.user.empty() ? "-" : rec.user}, {"reason", reason}})
            .inc();
        rec.reason = reason;
    }

    int retry_after_for(Role role) const { return role == Role::Completion ? cfg.retry_after.completion_s : cfg.retry_after.chat_s; }

    // ---- authentication ----

    // Sets `user` or writes the error response. `reason` explains a refusal for the audit log.
    bool authenticate(const httplib::Request& req, httplib::Response& res, std::string& user, std::string& reason) {
        const AuthMode mode = cfg.auth.mode;
        const ApiKey* key = nullptr;
        std::string cn;
        std::shared_ptr<const KeyStore> keys;
        {
            std::lock_guard lock(users_mutex);
            keys = users;
        }
        if (mode != AuthMode::Cert) key = keys->match(bearer_token(req.get_header_value("Authorization")));
        if (mode != AuthMode::Key && cfg.server.tls.enabled) {
            const auto cert = req.peer_cert();
            if (cert) cn = cert.subject_cn();
        }
        auto deny = [&](int status, const std::string& message, const char* why) {
            if (status == 401) res.set_header("WWW-Authenticate", "Bearer");
            send_error(res, status, message);
            reason = why;
            return false;
        };
        switch (mode) {
            case AuthMode::Key:
                if (!key) return deny(401, "a valid API key is required (Authorization: Bearer <key>)", "auth:key");
                user = key->name;
                break;
            case AuthMode::Cert:
                if (cn.empty()) return deny(401, "a client certificate issued by the OPCA CA is required", "auth:cert");
                user = cn;
                break;
            case AuthMode::KeyOrCert:
                if (key) user = key->name;
                else if (!cn.empty()) user = cn;
                else return deny(401, "an API key or a client certificate is required", "auth:none");
                break;
            case AuthMode::KeyAndCert:
                if (!key || cn.empty()) return deny(401, "both an API key and a client certificate are required", "auth:both");
                if (cn != key->name) return deny(403, "this API key does not belong to this certificate", "auth:mismatch");
                user = key->name;
                break;
        }
        if (!valid_scope(user)) return deny(403, "the user name must be 1-128 characters of [A-Za-z0-9-_.@:]", "auth:name");
        return true;
    }

    // ---- request rewriting ----

    // Validates the JSON body and clamps generation limits. Returns the body to forward.
    std::string prepare_body(const httplib::Request& req, Role role, int max_tokens, bool& stream) {
        if (req.body.empty()) throw std::invalid_argument("the request body is empty");
        json body = json::parse(req.body);  // throws json::parse_error
        if (!body.is_object()) throw std::invalid_argument("the request body must be a JSON object");
        const auto s = body.find("stream");
        stream = s != body.end() && s->is_boolean() && s->get<bool>();
        bool changed = false;
        if (role == Role::Completion || role == Role::Chat) {
            for (const char* field : kTokenFields) {
                const auto it = body.find(field);
                if (it == body.end() || !it->is_number()) continue;
                const double v = it->get<double>();
                if (v > max_tokens || v < 0) {  // n_predict = -1 means "unbounded" in llama.cpp
                    *it = max_tokens;
                    changed = true;
                }
            }
        }
        return changed ? body.dump() : req.body;
    }

    // Asks the context engine to add repository context. Returns the body to forward (the original
    // one when the engine is absent, slow or has nothing to add): context is an improvement, never
    // a reason to fail or delay a completion beyond its budget.
    std::string augment(const httplib::Request& req, const Route& route, AuditRecord& rec, std::string body) {
        if (!router.configured(Role::Context)) return body;
        auto skipped = [this](const char* why) {
            metrics.counter("opca_gateway_context_skipped_total", "Requests sent on without repository context", {{"reason", why}})
                .inc();
        };
        const auto cands = router.candidates(Role::Context);
        if (cands.empty()) {
            skipped("unavailable");
            return body;
        }
        const auto& b = cands.front();
        auto client = b->acquire();
        const int timeout_ms = route.role == Role::Completion ? cfg.context.completion_timeout_ms : cfg.context.chat_timeout_ms;
        client->set_read_timeout(std::chrono::milliseconds(timeout_ms));
        httplib::Headers h{{"X-OPCA-Scope", rec.user}, {"X-OPCA-Endpoint", route.name}, {"X-Request-Id", rec.request_id}};
        if (!b->api_key().empty()) h.emplace("Authorization", "Bearer " + b->api_key());
        if (req.has_header("X-OPCA-Context")) h.emplace("X-OPCA-Context", req.get_header_value("X-OPCA-Context"));
        const auto t0 = Clock::now();
        auto res = client->Post("/v1/context/augment", h, body, "application/json");
        metrics.histogram("opca_gateway_context_seconds", "Time spent asking the context engine", metrics::Registry::latency_buckets_seconds())
            .observe(std::chrono::duration<double>(Clock::now() - t0).count());
        if (!res) {
            if (res.error() == httplib::Error::Connection || res.error() == httplib::Error::ConnectionTimeout) b->report_connect_failure();
            skipped(res.error() == httplib::Error::Read ? "timeout" : "error");
            return body;  // the client saw an error: not returned to the pool
        }
        client->set_read_timeout(std::chrono::seconds(cfg.server.request_timeout_s));
        b->release(std::move(client));
        const std::string chunks = res->get_header_value("X-OPCA-Context-Chunks");
        rec.context_chunks = chunks.empty() ? 0 : std::atoi(chunks.c_str());
        if (res->status == 200) return std::move(res->body);
        if (res->status != 204) skipped("error");
        return body;
    }

    std::unique_ptr<httplib::Request> upstream_request(const httplib::Request& req, const Backend& b, const std::string& user,
                                                       const std::string& request_id, std::string body) {
        auto up = std::make_unique<httplib::Request>();
        up->method = req.method;
        up->path = req.path;
        // The one query parameter any backend takes: the review report format.
        if (const auto fmt = req.get_param_value("format"); fmt == "sarif" || fmt == "json") up->path += "?format=" + fmt;
        up->body = std::move(body);
        if (!up->body.empty()) up->set_header("Content-Type", "application/json");
        if (!b.api_key().empty()) up->set_header("Authorization", "Bearer " + b.api_key());
        up->set_header("X-OPCA-Scope", user);
        up->set_header("X-Request-Id", request_id);
        for (const char* h : {"X-OPCA-Priority", "X-OPCA-Role", "X-OPCA-Context", "Accept"}) {
            if (req.has_header(h)) up->set_header(h, req.get_header_value(h));
        }
        return up;
    }

    // ---- the proxy ----

    void handle(const httplib::Request& req, httplib::Response& res, const Route& route) {
        const auto start = Clock::now();
        const auto deadline = start + std::chrono::seconds(cfg.server.request_timeout_s);
        AuditRecord rec;
        rec.request_id = new_request_id();
        rec.endpoint = route.name;
        rec.method = req.method;
        rec.client_ip = req.remote_addr;
        res.set_header("X-Request-Id", rec.request_id);

        std::string reason;
        if (!authenticate(req, res, rec.user, reason)) {
            reject(rec, reason);
            rec.status = res.status;
            finish(rec, start);
            return;
        }
        if (!audit_ok.load()) {
            send_error(res, 503, "the gateway cannot write its audit log; ask the administrator");
            reject(rec, "audit_unavailable");
            rec.status = 503;
            count(rec);
            return;
        }

        Limiter::Rejection why;
        Limiter::Lease lease = limiter.admit(rec.user, why);
        if (!lease) {
            res.set_header("Retry-After", std::to_string(why.retry_after_s));
            send_error(res, 429, "rate limit reached (" + why.reason + "); retry after " + std::to_string(why.retry_after_s) + " s");
            reject(rec, "rate_limited:" + why.reason);
            rec.status = 429;
            finish(rec, start);
            return;
        }

        std::string body;
        bool stream = false;
        if (req.method == "POST") {
            try {
                body = prepare_body(req, route.role, cfg.limits_for(rec.user).max_tokens_per_request, stream);
            } catch (const std::exception& e) {
                send_error(res, 400, dynamic_cast<const json::exception*>(&e) ? "the request body is not valid JSON" : e.what());
                reject(rec, "bad_request");
                rec.status = 400;
                finish(rec, start);
                return;
            }
        }
        rec.stream = stream;
        if (req.method == "POST" && (route.role == Role::Completion || route.role == Role::Chat)) {
            body = augment(req, route, rec, std::move(body));
        }

        // Pick a backend; fail over on connection errors and on 503 from a busy backend.
        const auto candidates = router.candidates(route.role);
        if (candidates.empty()) {
            const int after = retry_after_for(route.role);
            res.set_header("Retry-After", std::to_string(after));
            send_error(res, 503, std::string("no ") + role_name(route.role) + " backend is available; retry after " +
                                     std::to_string(after) + " s");
            reject(rec, "no_backend");
            rec.status = 503;
            finish(rec, start);
            return;
        }
        std::unique_ptr<UpstreamCall> call;
        UpstreamCall::Head head;
        std::string last_error = "no backend answered";
        for (size_t i = 0; i < candidates.size(); ++i) {
            const auto& b = candidates[i];
            if (i > 0) {
                metrics.counter("opca_gateway_failovers_total", "Requests retried on another backend", {{"role", role_name(route.role)}})
                    .inc();
            }
            auto attempt = std::make_unique<UpstreamCall>(b, upstream_request(req, *b, rec.user, rec.request_id, body),
                                                          kMaxUpstreamBuffer);
            while (attempt->wait_head(kPoll) == UpstreamCall::Wait::Timeout) {
                if (req.is_connection_closed() || Clock::now() > deadline) break;
            }
            if (!attempt->has_head() && !attempt->finished()) {  // client gone or timed out
                attempt->cancel();
                const bool gone = req.is_connection_closed();
                if (!gone) send_error(res, 504, "the request timed out");
                rec.status = gone ? 499 : 504;
                rec.backend = b->name();
                finish(rec, start);
                return;
            }
            if (!attempt->has_head()) {
                if (attempt->connect_failed()) b->report_connect_failure();
                else b->report_failure(cfg.health.failure_threshold);
                last_error = attempt->error_text();
                OPCA_LOG_WARN("gateway", "backend %s failed (%s), request %s", b->name().c_str(), last_error.c_str(),
                              rec.request_id.c_str());
                continue;
            }
            head = attempt->head();
            if (head.status == 503 && i + 1 < candidates.size()) continue;  // busy or loading: spill over
            b->report_success();
            call = std::move(attempt);
            break;
        }
        if (!call) {
            const int after = retry_after_for(route.role);
            res.set_header("Retry-After", std::to_string(after));
            send_error(res, 502, "no backend could serve the request (" + last_error + ")");
            reject(rec, "backend_failed");
            rec.status = 502;
            finish(rec, start);
            return;
        }
        rec.backend = call->backend().name();
        rec.degraded = call->backend().config().tier > router.primary_tier(route.role);
        res.set_header("X-OPCA-Backend", rec.backend);
        if (rec.degraded) {
            res.set_header("X-OPCA-Degraded", "true");
            metrics.counter("opca_gateway_degraded_total", "Requests served by a fallback tier", {{"role", role_name(route.role)}})
                .inc();
        }
        if (head.status == 401 || head.status == 403) {
            OPCA_LOG_ERROR("gateway", "backend %s refused the gateway's credentials (%d); check api_key_file", rec.backend.c_str(),
                           head.status);
            call->cancel();
            send_error(res, 502, "the backend refused the gateway's credentials");
            rec.status = 502;
            finish(rec, start);
            return;
        }

        const bool sse = head.status == 200 && head.content_type.rfind("text/event-stream", 0) == 0;
        if (!sse) {
            respond_whole(req, res, std::move(call), head, rec, start, deadline, std::move(lease));
            return;
        }
        respond_stream(req, res, std::move(call), rec, start, deadline, std::move(lease));
    }

    void respond_whole(const httplib::Request& req, httplib::Response& res, std::unique_ptr<UpstreamCall> call,
                       const UpstreamCall::Head& head, AuditRecord& rec, Clock::time_point start, Clock::time_point deadline,
                       Limiter::Lease lease) {
        std::string out;
        while (true) {
            if (auto c = call->next_chunk(kPoll)) {
                out += *c;
                continue;
            }
            if (call->finished()) break;
            if (req.is_connection_closed() || Clock::now() > deadline) {
                call->cancel();
                const bool gone = req.is_connection_closed();
                if (!gone) send_error(res, 504, "the request timed out");
                rec.status = gone ? 499 : 504;
                finish(rec, start);
                return;
            }
        }
        if (call->failed()) {
            call->backend().report_failure(cfg.health.failure_threshold);
            send_error(res, 502, "the backend failed while answering (" + call->error_text() + ")");
            rec.status = 502;
            finish(rec, start);
            return;
        }
        Usage usage;
        if (head.content_type.find("json") != std::string::npos) {
            try {
                usage.absorb(json::parse(out));
            } catch (const json::exception&) {
            }
        }
        res.status = head.status;
        if (!head.retry_after.empty()) res.set_header("Retry-After", head.retry_after);
        if (content_log) content_log->write(rec.request_id, rec.user, rec.endpoint, req.body, out);
        res.set_content(std::move(out), head.content_type.empty() ? "application/json" : head.content_type);
        rec.status = head.status;
        rec.prompt_tokens = usage.prompt;
        rec.completion_tokens = usage.completion;
        rec.cached_tokens = usage.cached;
        limiter.charge(rec.user, usage.prompt, usage.completion);
        (void)lease;  // released when this returns
        finish(rec, start);
    }

    void respond_stream(const httplib::Request& req, httplib::Response& res, std::unique_ptr<UpstreamCall> call,
                        AuditRecord& rec, Clock::time_point start, Clock::time_point deadline, Limiter::Lease lease) {
        struct State {
            std::unique_ptr<UpstreamCall> call;
            Limiter::Lease lease;
            AuditRecord rec;
            Clock::time_point start;
            Clock::time_point deadline;
            StreamUsage usage;
            std::string request_body;   // debug content log only
            std::string response_body;  // debug content log only
            bool ended = false;
            State(std::unique_ptr<UpstreamCall> c, Limiter::Lease l) : call(std::move(c)), lease(std::move(l)) {}
        };
        auto st = std::make_shared<State>(std::move(call), std::move(lease));
        st->rec = rec;
        st->rec.status = 200;
        st->start = start;
        st->deadline = deadline;
        if (content_log) st->request_body = req.body;

        res.status = 200;
        res.set_header("Cache-Control", "no-cache");
        res.set_header("X-Accel-Buffering", "no");
        res.set_chunked_content_provider(
            "text/event-stream",
            [this, st](size_t, httplib::DataSink& sink) {
                if (st->ended) {
                    sink.done();
                    return true;
                }
                auto chunk = st->call->next_chunk(kPoll);
                if (chunk) {
                    if (st->rec.ttft_ms < 0) st->rec.ttft_ms = ms_since(st->start);
                    st->usage.feed(*chunk);
                    if (content_log && st->response_body.size() < kContentLogCap) st->response_body += *chunk;
                    if (!sink.write(chunk->data(), chunk->size())) {
                        st->call->cancel();
                        st->rec.status = 499;
                        return false;
                    }
                    return true;
                }
                if (st->call->finished()) {
                    if (st->call->failed()) {
                        st->call->backend().report_failure(cfg.health.failure_threshold);
                        const std::string ev = sse_event(error_body("the backend connection was lost", "server_error"));
                        sink.write(ev.data(), ev.size());
                        st->rec.status = 502;
                    }
                    st->ended = true;
                    sink.done();
                    return true;
                }
                if (!sink.is_writable()) {
                    st->call->cancel();
                    st->rec.status = 499;
                    return false;
                }
                if (Clock::now() > st->deadline) {
                    st->call->cancel();
                    const std::string ev = sse_event(error_body("the request timed out", "timeout"));
                    sink.write(ev.data(), ev.size());
                    st->rec.status = 504;
                    st->ended = true;
                    sink.done();
                }
                return true;
            },
            [this, st](bool success) {
                if (!success) {
                    st->call->cancel();
                    if (st->rec.status == 200) st->rec.status = 499;
                }
                const Usage& u = st->usage.usage();
                st->rec.prompt_tokens = u.prompt;
                st->rec.completion_tokens = u.completion;
                st->rec.cached_tokens = u.cached;
                limiter.charge(st->rec.user, u.prompt, u.completion);
                if (content_log) content_log->write(st->rec.request_id, st->rec.user, st->rec.endpoint, st->request_body, st->response_body);
                finish(st->rec, st->start);
                // The lease and the upstream call are released with `st`.
            });
    }

    // ---- /v1/models and /health ----

    void models(const httplib::Request& req, httplib::Response& res) {
        const auto start = Clock::now();
        AuditRecord rec;
        rec.request_id = new_request_id();
        rec.endpoint = "models";
        rec.method = req.method;
        rec.client_ip = req.remote_addr;
        std::string reason;
        if (!authenticate(req, res, rec.user, reason)) {
            reject(rec, reason);
            rec.status = res.status;
            finish(rec, start);
            return;
        }
        json data = json::array();
        std::set<std::string> seen;
        for (const auto& b : router.all()) {
            if (b->state() != BackendState::Healthy && b->state() != BackendState::Unknown) continue;
            auto client = b->make_client(cfg.health.timeout_ms * 2);
            httplib::Headers headers{{"X-OPCA-Scope", rec.user}};
            if (!b->api_key().empty()) headers.emplace("Authorization", "Bearer " + b->api_key());
            const auto r = client->Get("/v1/models", headers);
            if (!r || r->status != 200) continue;
            try {
                const json j = json::parse(r->body);
                for (const auto& m : j.value("data", json::array())) {
                    const std::string id = m.value("id", "");
                    if (!id.empty() && seen.insert(id).second) data.push_back(m);
                }
            } catch (const json::exception&) {
            }
        }
        res.set_content(json{{"object", "list"}, {"data", data}}.dump(), "application/json");
        rec.status = 200;
        finish(rec, start);
    }

    // ok: every configured role has a primary-tier backend; degraded: some role runs on a fallback
    // tier or not at all; unavailable: nothing can be served.
    json health(bool detailed, int& status) {
        json roles = json::object();
        bool any = false;
        bool degraded = false;
        for (Role role : {Role::Completion, Role::Chat, Role::Embed, Role::Review, Role::Context}) {
            if (!router.configured(role)) continue;
            const auto c = router.candidates(role);
            std::string s = "unavailable";
            if (!c.empty()) {
                any = true;
                s = c.front()->config().tier > router.primary_tier(role) ? "degraded" : "ok";
            }
            if (s != "ok") degraded = true;
            roles[role_name(role)] = s;
        }
        status = any ? 200 : 503;
        json out = {{"status", !any ? "unavailable" : degraded ? "degraded" : "ok"}, {"roles", roles}};
        if (!audit_ok.load()) {
            status = 503;
            out["status"] = "unavailable";
            out["audit"] = "failing";
        }
        if (detailed) {
            json backends = json::array();
            for (const auto& b : router.all()) {
                backends.push_back({{"name", b->name()}, {"state", state_name(b->state())}, {"tier", b->config().tier},
                                    {"in_flight", b->in_flight.load()}});
            }
            out["backends"] = backends;
        }
        return out;
    }

    // ---- wiring ----

    void configure() {
        auto& s = *http;
        const auto threads = static_cast<size_t>(cfg.server.threads);
        s.new_task_queue = [threads] { return new httplib::ThreadPool(threads); };
        s.set_payload_max_length(cfg.server.max_body_bytes);
        s.set_read_timeout(30, 0);
        s.set_write_timeout(30, 0);
        s.set_keep_alive_max_count(1000);

        auto post = [this, &s](const char* path, Route route) {
            s.Post(path, [this, route](const httplib::Request& req, httplib::Response& res) { handle(req, res, route); });
        };
        for (const char* p : {"/v1/completions", "/completions"}) post(p, {"completions", Role::Completion});
        post("/infill", {"infill", Role::Completion});
        post("/completion", {"completion", Role::Completion});  // llama-server native (Continue's llama.cpp provider)
        for (const char* p : {"/v1/chat/completions", "/chat/completions"}) post(p, {"chat", Role::Chat});
        for (const char* p : {"/v1/embeddings", "/embeddings"}) post(p, {"embeddings", Role::Embed});
        post("/v1/review", {"review", Role::Review});
        s.Get(R"(/v1/review/jobs/([0-9a-f]{32}))", [this](const httplib::Request& req, httplib::Response& res) {
            handle(req, res, {"review_job", Role::Review});
        });
        s.Get("/v1/review/rules", [this](const httplib::Request& req, httplib::Response& res) {
            handle(req, res, {"review_rules", Role::Review});
        });
        post("/v1/context/search", {"context_search", Role::Context});
        post("/v1/context/continue", {"context_continue", Role::Context});
        s.Get("/v1/context/status", [this](const httplib::Request& req, httplib::Response& res) {
            handle(req, res, {"context_status", Role::Context});
        });
        for (const char* p : {"/v1/models", "/models"}) {
            s.Get(p, [this](const httplib::Request& req, httplib::Response& res) { models(req, res); });
        }
        s.Get("/health", [this](const httplib::Request&, httplib::Response& res) {
            int status = 200;
            const json body = health(false, status);
            res.status = status;
            res.set_content(body.dump(), "application/json");
        });

        s.set_error_handler([this](const httplib::Request& req, httplib::Response& res) {
            if (!res.body.empty()) return;  // produced by a handler, already audited
            const int status = res.status;
            const std::string message = status == 404   ? "not found"
                                        : status == 405 ? "method not allowed"
                                        : status == 413 ? "the request body is too large (server.max_body_bytes)"
                                                        : "request failed";
            send_error(res, status, message);
            AuditRecord rec;
            rec.request_id = new_request_id();
            rec.endpoint = "unrouted";
            rec.method = req.method;
            rec.client_ip = req.remote_addr;
            rec.status = status;
            rec.reason = status == 413 ? "body_too_large" : "unrouted";
            finish(rec, Clock::now());
        });
        s.set_exception_handler([](const httplib::Request&, httplib::Response& res, const std::exception_ptr& ep) {
            try {
                if (ep) std::rethrow_exception(ep);
            } catch (const std::exception& e) {
                OPCA_LOG_ERROR("gateway", "unhandled exception: %s", e.what());
            } catch (...) {
                OPCA_LOG_ERROR("gateway", "unhandled non-standard exception");
            }
            send_error(res, 500, "internal error");
        });
    }

    void configure_metrics() {
        auto& s = *metrics_http;
        s.new_task_queue = [] { return new httplib::ThreadPool(2); };
        s.Get("/metrics", [this](const httplib::Request&, httplib::Response& res) {
            res.set_content(metrics.render(), "text/plain; version=0.0.4");
        });
        s.Get("/health", [this](const httplib::Request&, httplib::Response& res) {
            int status = 200;
            const json body = health(true, status);
            res.status = status;
            res.set_content(body.dump(), "application/json");
        });
    }
};

Gateway::Gateway(const Config& cfg, metrics::Registry& metrics, KeyStore users, AuditLog& audit, Router& router,
                 ContentLog* content_log)
    : impl_(std::make_unique<Impl>(cfg, metrics, std::move(users), audit, router, content_log)) {}

Gateway::~Gateway() { stop(); }

namespace {

int bind_server(httplib::Server& s, const std::string& host, int port) {
    int bound = -1;
    if (port == 0) bound = s.bind_to_any_port(host);
    else if (s.bind_to_port(host, port)) bound = port;
    if (bound <= 0) throw std::runtime_error("cannot listen on " + host + ":" + std::to_string(port));
    return bound;
}

}  // namespace

int Gateway::bind() { return bind_server(*impl_->http, impl_->cfg.server.host, impl_->cfg.server.port); }

int Gateway::bind_metrics() {
    if (!impl_->metrics_http) return 0;
    return bind_server(*impl_->metrics_http, impl_->cfg.metrics.host, impl_->cfg.metrics.port);
}

void Gateway::serve() { impl_->http->listen_after_bind(); }

void Gateway::serve_metrics() {
    if (impl_->metrics_http) impl_->metrics_http->listen_after_bind();
}

void Gateway::stop() {
    if (!impl_) return;
    if (impl_->http) impl_->http->stop();
    if (impl_->metrics_http) impl_->metrics_http->stop();
}

Limiter& Gateway::limiter() { return impl_->limiter; }

void Gateway::reload_users(KeyStore users) {
    auto fresh = std::make_shared<const KeyStore>(std::move(users));
    std::lock_guard lock(impl_->users_mutex);
    impl_->users = std::move(fresh);
}

}  // namespace opca::gateway
