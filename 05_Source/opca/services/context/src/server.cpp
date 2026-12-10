#include "opca/context/server.hpp"

#include "opca/common/log.hpp"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <chrono>

namespace opca::context {

namespace {

using json = nlohmann::json;
using Clock = std::chrono::steady_clock;

void send_error(httplib::Response& res, int status, const std::string& message) {
    res.status = status;
    const char* type = status == 401 ? "authentication_error" : status == 403 ? "permission_error" : status >= 500 ? "server_error"
                                                                                                                  : "invalid_request_error";
    res.set_content(json{{"error", {{"message", message}, {"type", type}}}}.dump(), "application/json");
}

json hit_json(const Hit& h) {
    return {{"repo", h.chunk.repo}, {"path", h.chunk.path}, {"start_line", h.chunk.start_line}, {"end_line", h.chunk.end_line},
            {"symbol", h.chunk.symbol}, {"kind", h.chunk.kind}, {"score", h.score}, {"text", h.chunk.text}};
}

}  // namespace

struct Server::Impl {
    const Config& cfg;
    Retriever& retriever;
    Indexer& indexer;
    Store& store;
    metrics::Registry& metrics;
    KeyStore keys;
    std::unique_ptr<httplib::Server> http;

    Impl(const Config& c, Retriever& r, Indexer& i, Store& s, metrics::Registry& m, KeyStore k)
        : cfg(c), retriever(r), indexer(i), store(s), metrics(m), keys(std::move(k)) {
        const auto& tls = cfg.server.tls;
        if (tls.enabled) {
            auto ssl = std::make_unique<httplib::SSLServer>(tls.cert_file.c_str(), tls.key_file.c_str(),
                                                            tls.client_ca_file.empty() ? nullptr : tls.client_ca_file.c_str());
            if (!ssl->is_valid()) throw std::runtime_error("TLS setup failed: check server.tls");
            http = std::move(ssl);
        } else {
            http = std::make_unique<httplib::Server>();
        }
        configure();
    }

    // The developer a request is for: X-OPCA-Scope from a forward-scope key (the gateway), else the key's own name.
    bool caller(const httplib::Request& req, httplib::Response& res, std::string& user) {
        const std::string scope = req.get_header_value("X-OPCA-Scope");
        if (keys.enabled()) {
            const ApiKey* key = keys.match(bearer_token(req.get_header_value("Authorization")));
            if (!key) {
                send_error(res, 401, "a valid API key is required");
                return false;
            }
            user = key->name;
            if (!scope.empty()) {
                if (!key->forward_scope) {
                    send_error(res, 403, "this key may not set X-OPCA-Scope");
                    return false;
                }
                user = scope;
            }
        } else {
            user = scope.empty() ? "anonymous" : scope;
        }
        if (!valid_scope(user)) {
            send_error(res, 400, "X-OPCA-Scope must be 1-128 characters of [A-Za-z0-9-_.@:]");
            return false;
        }
        return true;
    }

    template <typename Fn>
    httplib::Server::Handler guarded(const char* endpoint, Fn fn) {
        return [this, endpoint, fn](const httplib::Request& req, httplib::Response& res) {
            const auto t0 = Clock::now();
            std::string user;
            if (caller(req, res, user)) {
                try {
                    fn(req, res, user);
                } catch (const json::exception&) {
                    send_error(res, 400, "the request body is not valid JSON");
                } catch (const std::exception& e) {
                    OPCA_LOG_WARN("server", "%s: %s", endpoint, e.what());
                    send_error(res, 503, "context engine error");
                }
            }
            const int status = res.status <= 0 ? 200 : res.status;
            metrics.counter("opca_context_http_requests_total", "Requests by endpoint and status",
                            {{"endpoint", endpoint}, {"status", std::to_string(status)}})
                .inc();
            metrics.histogram("opca_context_http_request_seconds", "Request latency", metrics::Registry::latency_buckets_seconds(),
                              {{"endpoint", endpoint}})
                .observe(std::chrono::duration<double>(Clock::now() - t0).count());
            OPCA_LOG_DEBUG("audit", "user=%s endpoint=%s status=%d latency_ms=%.1f", user.c_str(), endpoint, status,
                           std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
        };
    }

    void configure() {
        auto& s = *http;
        const auto threads = static_cast<size_t>(cfg.server.threads);
        s.new_task_queue = [threads] { return new httplib::ThreadPool(threads); };
        s.set_payload_max_length(cfg.server.max_body_bytes);
        s.set_read_timeout(30, 0);
        s.set_write_timeout(30, 0);

        s.Post("/v1/context/augment", guarded("augment", [this](const httplib::Request& req, httplib::Response& res, const std::string& user) {
                   const std::string endpoint = req.get_header_value("X-OPCA-Endpoint");
                   if (endpoint != "infill" && endpoint != "completions" && endpoint != "completion" && endpoint != "chat") {
                       send_error(res, 400, "X-OPCA-Endpoint must be infill, completions, completion or chat");
                       return;
                   }
                   const bool want = req.get_header_value("X-OPCA-Context") == "repo";
                   auto r = retriever.augment(endpoint, json::parse(req.body), user, want);
                   res.set_header("X-OPCA-Context-Chunks", std::to_string(r.chunks));
                   res.set_header("X-OPCA-Context-Tokens", std::to_string(r.tokens));
                   if (!r.changed) {
                       res.status = 204;
                       return;
                   }
                   res.set_content(r.body.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
               }));

        s.Post("/v1/context/search", guarded("search", [this](const httplib::Request& req, httplib::Response& res, const std::string& user) {
                   const json b = json::parse(req.body);
                   if (!b.is_object() || !b.contains("query") || !b["query"].is_string()) {
                       send_error(res, 400, "query (string) is required");
                       return;
                   }
                   const int k = std::clamp(b.value("top_k", cfg.retrieval.top_k), 1, 50);
                   std::vector<std::string> repos;
                   if (b.contains("repos") && b["repos"].is_array()) {
                       for (const auto& r : b["repos"]) {
                           if (r.is_string()) repos.push_back(r.get<std::string>());
                       }
                   }
                   json data = json::array();
                   for (const auto& h : retriever.search(b["query"].get<std::string>(), user, k, repos)) data.push_back(hit_json(h));
                   res.set_content(json{{"object", "list"}, {"data", data}}.dump(-1, ' ', false, json::error_handler_t::replace),
                                   "application/json");
               }));

        s.Post("/v1/context/continue", guarded("continue", [this](const httplib::Request& req, httplib::Response& res, const std::string& user) {
                   const json b = json::parse(req.body);
                   std::string q = b.value("query", std::string());
                   if (q.empty()) q = b.value("fullInput", std::string());
                   json items = json::array();
                   for (const auto& h : retriever.search(q, user, cfg.retrieval.top_k)) {
                       const std::string name = h.chunk.repo + "/" + h.chunk.path + ":" + std::to_string(h.chunk.start_line);
                       items.push_back({{"name", name},
                                        {"description", h.chunk.symbol.empty() ? name : h.chunk.symbol},
                                        {"content", "```" + h.chunk.path + "\n" + h.chunk.text + "\n```"}});
                   }
                   res.set_content(items.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
               }));

        s.Get("/v1/context/status", guarded("status", [this](const httplib::Request&, httplib::Response& res, const std::string& user) {
                  json repos = json::array();
                  const auto visible = cfg.repos_for(user);
                  for (const auto& r : indexer.status()) {
                      if (std::find(visible.begin(), visible.end(), r.name) == visible.end()) continue;
                      repos.push_back({{"name", r.name}, {"kind", r.kind}, {"state", r.state}, {"revision", r.revision},
                                       {"error", r.error}, {"last_run_unix", r.last_run_unix}, {"last_seconds", r.last_seconds},
                                       {"files_changed", r.files_changed}, {"files_removed", r.files_removed},
                                       {"chunks_embedded", r.chunks_embedded}, {"chunks_cached", r.chunks_cached},
                                       {"secrets_redacted", r.secrets_redacted}});
                  }
                  const auto st = store.stats();
                  res.set_content(json{{"repos", repos},
                                       {"index", {{"chunks", st.chunks}, {"files", st.files}, {"vectors", st.vectors},
                                                  {"graph_elements", st.graph_elements}, {"graph_deleted", st.graph_deleted},
                                                  {"dims", st.dims}}},
                                       {"tokenizer", retriever.tokenizer().exact() ? "model" : "estimate"}}
                                      .dump(),
                                  "application/json");
              }));

        s.Post("/v1/context/reindex", guarded("reindex", [this](const httplib::Request&, httplib::Response& res, const std::string&) {
                   indexer.trigger();
                   res.status = 202;
                   res.set_content(R"({"status":"started"})", "application/json");
               }));

        s.Get("/health", [this](const httplib::Request&, httplib::Response& res) {
            bool any_ready = cfg.repos.empty();
            for (const auto& r : indexer.status()) any_ready = any_ready || r.state == "ready";
            res.set_content(json{{"status", any_ready ? "ok" : "indexing"}}.dump(), "application/json");
        });
        s.Get("/metrics", [this](const httplib::Request&, httplib::Response& res) {
            res.set_content(metrics.render(), "text/plain; version=0.0.4");
        });
        s.set_error_handler([](const httplib::Request&, httplib::Response& res) {
            if (!res.body.empty()) return;
            send_error(res, res.status, res.status == 413 ? "the request body is too large" : "not found");
        });
    }
};

Server::Server(const Config& cfg, Retriever& retriever, Indexer& indexer, Store& store, metrics::Registry& metrics, KeyStore keys)
    : impl_(std::make_unique<Impl>(cfg, retriever, indexer, store, metrics, std::move(keys))) {}

Server::~Server() { stop(); }

int Server::bind() {
    const auto& host = impl_->cfg.server.host;
    const int port = impl_->cfg.server.port;
    int bound = -1;
    if (port == 0) bound = impl_->http->bind_to_any_port(host);
    else if (impl_->http->bind_to_port(host, port)) bound = port;
    if (bound <= 0) throw std::runtime_error("cannot listen on " + host + ":" + std::to_string(port));
    return bound;
}

void Server::serve() { impl_->http->listen_after_bind(); }

void Server::stop() {
    if (impl_ && impl_->http) impl_->http->stop();
}

bool Server::running() const { return impl_->http->is_running(); }

}  // namespace opca::context
