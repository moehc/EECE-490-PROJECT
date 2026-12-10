#include "opca/review/server.hpp"

#include "opca/common/log.hpp"

#include <httplib.h>
#include <nlohmann/json.hpp>

namespace opca::review {

namespace {

using json = nlohmann::json;

void send_error(httplib::Response& res, int status, const std::string& message) {
    res.status = status;
    const char* type = status == 401 ? "authentication_error" : status == 403 ? "permission_error" : status == 404 ? "not_found_error"
                       : status >= 500                                                                       ? "server_error"
                                                                                                             : "invalid_request_error";
    res.set_content(json{{"error", {{"message", message}, {"type", type}}}}.dump(), "application/json");
}

bool wants_sarif(const httplib::Request& req, const json& body) {
    if (req.get_param_value("format") == "sarif") return true;
    if (req.get_header_value("Accept").find("application/sarif+json") != std::string::npos) return true;
    return body.is_object() && body.contains("options") && body["options"].is_object() && body["options"].value("format", "") == "sarif";
}

void send_report(httplib::Response& res, const Report& r, bool sarif) {
    if (sarif) res.set_content(to_sarif(r).dump(2, ' ', false, json::error_handler_t::replace), "application/sarif+json");
    else res.set_content(to_json(r).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
}

}  // namespace

struct Server::Impl {
    const Config& cfg;
    Reviewer& reviewer;
    metrics::Registry& metrics;
    KeyStore keys;
    std::unique_ptr<httplib::Server> http;

    Impl(const Config& c, Reviewer& r, metrics::Registry& m, KeyStore k) : cfg(c), reviewer(r), metrics(m), keys(std::move(k)) {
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

    void count(const char* endpoint, int status) {
        metrics.counter("opca_review_http_requests_total", "Requests by endpoint and status",
                        {{"endpoint", endpoint}, {"status", std::to_string(status)}})
            .inc();
    }

    void configure() {
        auto& s = *http;
        const auto threads = static_cast<size_t>(cfg.server.threads);
        s.new_task_queue = [threads] { return new httplib::ThreadPool(threads); };
        s.set_payload_max_length(cfg.server.max_body_bytes);
        s.set_read_timeout(60, 0);
        s.set_write_timeout(60, 0);

        s.Post("/v1/review", [this](const httplib::Request& req, httplib::Response& res) {
            std::string user;
            if (!caller(req, res, user)) return count("review", res.status);
            json body;
            try {
                body = json::parse(req.body);
                ReviewRequest r = parse_request(body, cfg);
                r.user = user;
                size_t bytes = 0;
                for (const auto& f : r.files) bytes += f.content.size();
                const bool async = (body.contains("options") && body["options"].is_object() && body["options"].value("async", false)) ||
                                   bytes > cfg.review.sync_max_bytes;
                if (async) {
                    const std::string id = reviewer.submit(std::move(r));
                    res.status = 202;
                    res.set_content(json{{"id", id}, {"status", "queued"}, {"url", "/v1/review/jobs/" + id}}.dump(), "application/json");
                } else {
                    send_report(res, reviewer.run(r), wants_sarif(req, body));
                }
            } catch (const json::exception&) {
                send_error(res, 400, "the request body is not valid JSON");
            } catch (const RequestError& e) {
                send_error(res, 400, e.what());
            } catch (const std::exception& e) {
                OPCA_LOG_ERROR("server", "review failed: %s", e.what());
                send_error(res, 500, "review failed");
            }
            count("review", res.status <= 0 ? 200 : res.status);
        });

        s.Get(R"(/v1/review/jobs/([0-9a-f]{32}))", [this](const httplib::Request& req, httplib::Response& res) {
            std::string user;
            if (!caller(req, res, user)) return count("job", res.status);
            const auto job = reviewer.job(req.matches[1], user);
            if (!job) {
                send_error(res, 404, "no such job");
                return count("job", 404);
            }
            if (job->state == Reviewer::JobState::Done) {
                if (wants_sarif(req, json())) {
                    send_report(res, job->report, true);
                } else {
                    res.set_content(json{{"id", job->id}, {"status", "done"}, {"result", to_json(job->report)}}
                                        .dump(-1, ' ', false, json::error_handler_t::replace),
                                    "application/json");
                }
            } else {
                json j = {{"id", job->id}, {"status", job_state_name(job->state)}};
                if (!job->error.empty()) j["error"] = job->error;
                res.set_content(j.dump(), "application/json");
            }
            count("job", 200);
        });

        s.Get("/v1/review/rules", [this](const httplib::Request& req, httplib::Response& res) {
            std::string user;
            if (!caller(req, res, user)) return;
            json rules = json::array();
            for (const auto& r : builtin_rules()) {
                rules.push_back({{"id", r.id}, {"name", r.name}, {"cwe", "CWE-" + std::to_string(r.cwe)},
                                 {"severity", severity_name(r.severity)}, {"description", r.description}});
            }
            res.set_content(json{{"rules", rules}}.dump(), "application/json");
        });

        s.Get("/health", [](const httplib::Request&, httplib::Response& res) { res.set_content(R"({"status":"ok"})", "application/json"); });
        s.Get("/metrics", [this](const httplib::Request&, httplib::Response& res) {
            res.set_content(metrics.render(), "text/plain; version=0.0.4");
        });
        s.set_error_handler([](const httplib::Request&, httplib::Response& res) {
            if (!res.body.empty()) return;
            send_error(res, res.status, res.status == 413 ? "the request body is too large (server.max_body_bytes)" : "not found");
        });
    }
};

Server::Server(const Config& cfg, Reviewer& reviewer, metrics::Registry& metrics, KeyStore keys)
    : impl_(std::make_unique<Impl>(cfg, reviewer, metrics, std::move(keys))) {}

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

}  // namespace opca::review
