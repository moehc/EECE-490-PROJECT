#include "opca/inferd/server.hpp"

#include "opca/common/log.hpp"
#include "opca/common/sse.hpp"
#include "opca/inferd/protocol.hpp"

#include <httplib.h>

#include <chrono>
#include <ctime>
#include <optional>

namespace opca::inferd {

namespace {

using Clock = std::chrono::steady_clock;
using protocol::ApiError;
using protocol::Caller;
using protocol::json;

constexpr auto kPollInterval = std::chrono::milliseconds(50);

double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

const char* error_type_for(int status) {
    if (status == 401) return "authentication_error";
    if (status == 403) return "permission_error";
    if (status == 404) return "not_found_error";
    if (status == 413) return "request_too_large";
    if (status == 429 || status == 503) return "server_busy";
    if (status == 504) return "timeout";
    if (status >= 500) return "server_error";
    return "invalid_request_error";
}

// One line per request: who, endpoint, outcome, latency and token counts. Never content.
struct Audit {
    std::string client;
    std::string endpoint;
    Clock::time_point start = Clock::now();
    int status = 200;
    Timings timings;
    bool has_timings = false;
    bool stream = false;

    void write() const {
        if (has_timings) {
            OPCA_LOG_INFO("audit",
                          "client=%s endpoint=%s status=%d stream=%d prompt_tokens=%d cached_tokens=%d "
                          "completion_tokens=%d ttft_ms=%.1f latency_ms=%.1f",
                          client.c_str(), endpoint.c_str(), status, stream ? 1 : 0, timings.n_prompt, timings.n_cached,
                          timings.n_generated, timings.ttft_ms, ms_since(start));
        } else {
            OPCA_LOG_INFO("audit", "client=%s endpoint=%s status=%d latency_ms=%.1f", client.c_str(), endpoint.c_str(),
                          status, ms_since(start));
        }
    }
};

}  // namespace

struct Server::Impl {
    Config cfg;
    Engine& engine;
    metrics::Registry& metrics;
    KeyStore keys;
    std::unique_ptr<httplib::Server> http;
    bool mtls = false;

    Impl(const Config& c, Engine& e, metrics::Registry& m, KeyStore k)
        : cfg(c), engine(e), metrics(m), keys(std::move(k)) {
        const auto& tls = cfg.server.tls;
        if (tls.enabled) {
            auto ssl = std::make_unique<httplib::SSLServer>(
                tls.cert_file.c_str(), tls.key_file.c_str(),
                tls.client_ca_file.empty() ? nullptr : tls.client_ca_file.c_str());
            if (!ssl->is_valid()) {
                throw std::runtime_error("TLS setup failed: check server.tls cert_file, key_file and client_ca_file");
            }
            mtls = !tls.client_ca_file.empty();
            http = std::move(ssl);
        } else {
            http = std::make_unique<httplib::Server>();
        }
        configure();
    }

    void count(const std::string& endpoint, int status, Clock::time_point start) {
        metrics
            .counter("opca_inferd_http_requests_total", "HTTP requests by endpoint and status",
                     {{"endpoint", endpoint}, {"status", std::to_string(status)}})
            .inc();
        metrics
            .histogram("opca_inferd_http_request_seconds", "HTTP request latency (to the last byte for streams)",
                       metrics::Registry::latency_buckets_seconds(), {{"endpoint", endpoint}})
            .observe(ms_since(start) / 1000.0);
    }

    static void send_error(httplib::Response& res, int status, const std::string& message, const std::string& type,
                           const std::string& param = {}) {
        res.status = status;
        res.set_content(protocol::dump(protocol::error_body(message, type, param)), "application/json");
    }

    // Establishes the caller; on failure writes the error response and returns false.
    bool authenticate(const httplib::Request& req, httplib::Response& res, Caller& caller) {
        if (keys.enabled()) {
            const auto header = req.get_header_value("Authorization");
            const ApiKey* key = keys.match(bearer_token(header));
            if (!key) {
                caller.client = "unauthenticated";
                res.set_header("WWW-Authenticate", "Bearer");
                send_error(res, 401, "a valid API key is required (Authorization: Bearer <key>)", "authentication_error");
                return false;
            }
            caller.client = key->name;
            caller.scope = "key:" + key->name;
            if (req.has_header("X-OPCA-Scope")) {
                if (!key->forward_scope) {
                    send_error(res, 403, "this key may not set X-OPCA-Scope", "permission_error");
                    return false;
                }
                const auto scope = req.get_header_value("X-OPCA-Scope");
                if (!valid_scope(scope)) {
                    send_error(res, 400, "X-OPCA-Scope must be 1-128 characters of [A-Za-z0-9-_.@:]", "invalid_request_error");
                    return false;
                }
                caller.scope = "user:" + scope;
                caller.client = key->name + "/" + scope;
            }
        } else if (mtls) {
            const auto cert = req.peer_cert();
            const std::string cn = cert ? cert.subject_cn() : std::string();
            caller.client = cn.empty() ? "mtls" : "cert:" + cn;
            caller.scope = caller.client;
        }
        const auto priority = req.get_header_value("X-OPCA-Priority");
        if (priority == "background") caller.background = true;
        else if (!priority.empty() && priority != "normal") {
            send_error(res, 400, "X-OPCA-Priority must be normal or background", "invalid_request_error");
            return false;
        }
        const auto role = req.get_header_value("X-OPCA-Role");
        if (role == "review") {
            caller.chat_role = engine.model_for_role("review") ? "review" : "chat";
            caller.background = true;
        } else if (!role.empty() && role != "chat") {
            send_error(res, 400, "X-OPCA-Role must be chat or review", "invalid_request_error");
            return false;
        }
        return true;
    }

    template <typename Fn>
    httplib::Server::Handler guarded(const std::string& endpoint, Fn fn) {
        return [this, endpoint, fn](const httplib::Request& req, httplib::Response& res) {
            auto audit = std::make_shared<Audit>();
            audit->endpoint = endpoint;
            Caller caller;
            const bool authenticated = authenticate(req, res, caller);
            audit->client = caller.client;
            if (!authenticated) {
                audit->status = res.status;
                audit->write();
                count(endpoint, res.status, audit->start);
                return;
            }
            bool streaming = false;
            try {
                streaming = fn(req, res, caller, audit);
            } catch (const ApiError& e) {
                send_error(res, e.status, e.what(), e.type, e.param);
            } catch (const EngineError& e) {
                send_error(res, e.status, e.what(), error_type_for(e.status));
            } catch (const json::exception&) {
                send_error(res, 400, "the request body is not valid JSON", "invalid_request_error");
            } catch (const std::exception& e) {
                OPCA_LOG_ERROR("server", "endpoint %s: %s", endpoint.c_str(), e.what());
                send_error(res, 500, "internal error", "server_error");
            }
            if (!streaming) {  // streams log and count when they end
                audit->status = res.status == -1 ? 200 : res.status;  // -1: not set yet, sent as 200
                audit->write();
                count(endpoint, audit->status, audit->start);
            }
        };
    }

    static json parse_body(const httplib::Request& req) {
        if (req.body.empty()) throw ApiError(400, "the request body is empty");
        return json::parse(req.body);
    }

    // Runs a generation request; returns true if the response is a stream.
    bool generate(const httplib::Request& req, httplib::Response& res, protocol::GenPlan plan,
                  const std::shared_ptr<Audit>& audit, const std::string& endpoint) {
        const std::string id = protocol::new_id(plan.format == protocol::Format::Chat ? "chatcmpl-" : "cmpl-");
        const int64_t created = static_cast<int64_t>(std::time(nullptr));
        const auto deadline = Clock::now() + std::chrono::seconds(cfg.server.request_timeout_s);
        auto ch = engine.submit(std::move(plan.req));
        const double pre_ms = ms_since(audit->start);
        audit->stream = plan.stream;

        if (!plan.stream) {
            std::string text;
            while (true) {
                auto ev = ch->pop(kPollInterval);
                if (!ev) {
                    if (req.is_connection_closed()) {
                        ch->cancel();
                        res.status = 499;  // client closed the request; nothing is sent
                        return false;
                    }
                    if (Clock::now() > deadline) {
                        ch->cancel();
                        throw ApiError(504, "the request timed out", {}, "timeout");
                    }
                    continue;
                }
                if (ev->kind == Event::Kind::Text) {
                    text += ev->text;
                } else if (ev->kind == Event::Kind::Error) {
                    throw ApiError(ev->status, ev->error, {}, error_type_for(ev->status));
                } else {
                    ev->timings.http_pre_ms = pre_ms;
                    audit->timings = ev->timings;
                    audit->has_timings = true;
                    res.set_content(protocol::dump(protocol::full_response(plan, id, created, text, *ev)),
                                    "application/json");
                    return false;
                }
            }
        }

        struct StreamState {
            std::shared_ptr<Channel> ch;
            protocol::GenPlan plan;
            std::string id;
            int64_t created = 0;
            Clock::time_point deadline;
            bool sent_first = false;
            bool finished = false;
            double pre_ms = 0;
            double first_write_ms = 0;
        };
        auto st = std::make_shared<StreamState>();
        st->ch = ch;
        st->plan = std::move(plan);
        st->id = id;
        st->created = created;
        st->deadline = deadline;
        st->pre_ms = pre_ms;
        res.set_header("Cache-Control", "no-cache");
        res.set_header("X-Accel-Buffering", "no");
        res.set_chunked_content_provider(
            "text/event-stream",
            [st, audit](size_t, httplib::DataSink& sink) {
                if (st->finished) {
                    sink.done();
                    return true;
                }
                auto ev = st->ch->pop(kPollInterval);
                std::string out;
                if (!ev) {
                    if (!sink.is_writable()) {
                        st->ch->cancel();
                        audit->status = 499;
                        return false;
                    }
                    if (Clock::now() <= st->deadline) return true;
                    st->ch->cancel();
                    out = sse_event(protocol::dump(protocol::error_body("the request timed out", "timeout")));
                    audit->status = 504;
                    st->finished = true;
                } else if (ev->kind == Event::Kind::Text) {
                    for (const auto& p : protocol::stream_text(st->plan, st->id, st->created, ev->text, !st->sent_first)) {
                        out += sse_event(p);
                    }
                    st->sent_first = true;
                } else if (ev->kind == Event::Kind::Done) {
                    if (!st->sent_first && st->plan.format == protocol::Format::Chat) {
                        for (const auto& p : protocol::stream_text(st->plan, st->id, st->created, "", true)) out += sse_event(p);
                    }
                    ev->timings.http_pre_ms = st->pre_ms;
                    ev->timings.http_first_write_ms = st->first_write_ms;
                    for (const auto& p : protocol::stream_done(st->plan, st->id, st->created, *ev)) out += sse_event(p);
                    audit->timings = ev->timings;
                    audit->has_timings = true;
                    st->finished = true;
                } else {
                    out = sse_event(protocol::dump(protocol::error_body(ev->error, error_type_for(ev->status))));
                    audit->status = ev->status;
                    st->finished = true;
                }
                if (!out.empty() && !sink.write(out.data(), out.size())) {
                    st->ch->cancel();
                    audit->status = 499;
                    return false;
                }
                if (st->sent_first && st->first_write_ms == 0) st->first_write_ms = ms_since(audit->start);
                if (st->finished) sink.done();
                return true;
            },
            [this, st, audit, endpoint](bool success) {
                if (!success) {
                    st->ch->cancel();
                    if (audit->status == 200) audit->status = 499;
                }
                audit->write();
                count(endpoint, audit->status, audit->start);
            });
        return true;
    }

    void route(const std::string& path, const std::string& endpoint,
               protocol::GenPlan (*parse)(const json&, const Engine&, const Caller&)) {
        http->Post(path, guarded(endpoint, [this, parse, endpoint](const httplib::Request& req, httplib::Response& res,
                                                                    const Caller& caller, const std::shared_ptr<Audit>& audit) {
            return generate(req, res, parse(parse_body(req), engine, caller), audit, endpoint);
        }));
    }

    void configure() {
        auto& s = *http;
        const auto threads = static_cast<size_t>(cfg.server.threads);
        s.new_task_queue = [threads] { return new httplib::ThreadPool(threads); };
        s.set_payload_max_length(cfg.server.max_body_bytes);
        s.set_read_timeout(30, 0);
        s.set_write_timeout(30, 0);
        s.set_keep_alive_max_count(1000);

        for (const char* p : {"/v1/completions", "/completions"}) route(p, "completions", &protocol::parse_completions);
        route("/infill", "infill", &protocol::parse_infill);
        route("/completion", "completion", &protocol::parse_completion_native);
        for (const char* p : {"/v1/chat/completions", "/chat/completions"}) route(p, "chat", &protocol::parse_chat);

        for (const char* p : {"/v1/embeddings", "/embeddings"}) {
            s.Post(p, guarded("embeddings", [this](const httplib::Request& req, httplib::Response& res, const Caller& caller,
                                                   const std::shared_ptr<Audit>& audit) {
                       auto plan = protocol::parse_embeddings(parse_body(req), engine, caller);
                       auto ch = engine.submit(plan.req);
                       const auto deadline = Clock::now() + std::chrono::seconds(cfg.server.request_timeout_s);
                       while (true) {
                           auto ev = ch->pop(kPollInterval);
                           if (!ev) {
                               if (req.is_connection_closed()) {
                                   ch->cancel();
                                   res.status = 499;
                                   return false;
                               }
                               if (Clock::now() > deadline) {
                                   ch->cancel();
                                   throw ApiError(504, "the request timed out", {}, "timeout");
                               }
                               continue;
                           }
                           if (ev->kind == Event::Kind::Error) throw ApiError(ev->status, ev->error, {}, error_type_for(ev->status));
                           if (ev->kind == Event::Kind::Done) {
                               audit->timings = ev->timings;
                               audit->has_timings = true;
                               res.set_content(protocol::dump(protocol::embeddings_response(plan, *ev)), "application/json");
                               return false;
                           }
                       }
                   }));
        }
        for (const char* p : {"/v1/models", "/models"}) {
            s.Get(p, guarded("models", [this](const httplib::Request&, httplib::Response& res, const Caller&,
                                              const std::shared_ptr<Audit>&) {
                      if (!engine.ready()) throw ApiError(503, "models are still loading", {}, "server_busy");
                      res.set_content(protocol::dump(protocol::models_response(engine.status())), "application/json");
                      return false;
                  }));
        }
        s.Get("/health", [this](const httplib::Request&, httplib::Response& res) {
            if (!engine.ready()) {
                res.status = 503;
                res.set_content(R"({"status":"loading"})", "application/json");
                return;
            }
            json models = json::array();
            for (const auto& m : engine.status()) {
                models.push_back({{"id", m.id}, {"roles", m.roles}, {"slots_busy", m.slots_busy},
                                  {"slots_total", m.slots_total}, {"queued", m.queued}});
            }
            res.set_content(protocol::dump({{"status", "ok"}, {"models", models}}), "application/json");
        });
        s.Get("/metrics", [this](const httplib::Request&, httplib::Response& res) {
            res.set_content(metrics.render(), "text/plain; version=0.0.4");
        });

        s.set_error_handler([](const httplib::Request&, httplib::Response& res) {
            if (!res.body.empty()) return;
            const int status = res.status;
            std::string message = status == 404   ? "not found"
                                  : status == 405 ? "method not allowed"
                                  : status == 413 ? "the request body is too large"
                                                  : "request failed";
            res.set_content(protocol::dump(protocol::error_body(message, error_type_for(status))), "application/json");
        });
        s.set_exception_handler([](const httplib::Request&, httplib::Response& res, const std::exception_ptr& ep) {
            try {
                if (ep) std::rethrow_exception(ep);
            } catch (const std::exception& e) {
                OPCA_LOG_ERROR("server", "unhandled exception: %s", e.what());
            } catch (...) {
                OPCA_LOG_ERROR("server", "unhandled non-standard exception");
            }
            send_error(res, 500, "internal error", "server_error");
        });
    }
};

Server::Server(const Config& cfg, Engine& engine, metrics::Registry& metrics, KeyStore keys)
    : impl_(std::make_unique<Impl>(cfg, engine, metrics, std::move(keys))) {}

Server::~Server() { stop(); }

int Server::bind() {
    const auto& host = impl_->cfg.server.host;
    const int port = impl_->cfg.server.port;
    int bound = -1;
    if (port == 0) {
        bound = impl_->http->bind_to_any_port(host);
    } else if (impl_->http->bind_to_port(host, port)) {
        bound = port;
    }
    if (bound <= 0) {
        throw std::runtime_error("cannot listen on " + host + ":" + std::to_string(port));
    }
    return bound;
}

void Server::serve() { impl_->http->listen_after_bind(); }

void Server::stop() {
    if (impl_ && impl_->http) impl_->http->stop();
}

bool Server::running() const { return impl_->http->is_running(); }

}  // namespace opca::inferd
