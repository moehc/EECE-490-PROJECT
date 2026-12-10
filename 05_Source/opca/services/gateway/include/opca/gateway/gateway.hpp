#pragma once
// opca-gatewayd: the only component IDEs talk to. TLS (optionally mTLS), per-user authentication
// and rate limits, request size limits, routing with fallback tiers, health checks, and a
// tamper-evident audit log. It forwards to the services with a service key and tells them which
// user a request belongs to (X-OPCA-Scope), so caches stay isolated per developer.
//
// Endpoints (same shapes as opca-inferd, so IDE extensions work unchanged):
//   POST /v1/completions, /completions, /infill, /completion   role completion
//   POST /v1/chat/completions, /chat/completions   role chat
//   POST /v1/embeddings, /embeddings               role embed
//   POST /v1/review, GET /v1/review/jobs/<id>, GET /v1/review/rules   role review (opca-reviewd, M5)
//   POST /v1/context/search, /v1/context/continue, GET /v1/context/status   role context (M4)
// Completion and chat requests are first offered to a "context" backend (opca-contextd), which
// adds repository snippets; it gets context.completion_timeout_ms / chat_timeout_ms to answer.
//   GET  /v1/models, /models                       union of the healthy backends' models
//   GET  /health                                   no auth; {"status": ok | degraded | unavailable}
// The optional metrics listener (metrics.port) serves GET /metrics and GET /health in plain HTTP
// for Prometheus on the internal network.
//
// Status codes added by the gateway: 401/403 auth, 413 body too large, 429 rate limited
// (Retry-After), 503 no backend available (Retry-After), 502 backend failed mid-request,
// 504 timeout. Bodies are never logged unless the process was started with --debug-log-content.

#include "opca/common/keys.hpp"
#include "opca/common/metrics.hpp"
#include "opca/gateway/audit.hpp"
#include "opca/gateway/backends.hpp"
#include "opca/gateway/config.hpp"
#include "opca/gateway/limiter.hpp"

#include <memory>
#include <string>

namespace opca::gateway {

// Debug-only log of request and response bodies (--debug-log-content PATH). One JSON line per
// request: request_id, user, endpoint, request body, response body (truncated at 1 MiB each).
class ContentLog {
public:
    explicit ContentLog(const std::string& path);  // throws std::runtime_error
    ~ContentLog();
    void write(const std::string& request_id, const std::string& user, const std::string& endpoint,
               const std::string& request_body, const std::string& response_body);

private:
    std::mutex mutex_;
    int fd_ = -1;
};

class Gateway {
public:
    Gateway(const Config& cfg, metrics::Registry& metrics, KeyStore users, AuditLog& audit, Router& router,
            ContentLog* content_log = nullptr);
    ~Gateway();
    Gateway(const Gateway&) = delete;
    Gateway& operator=(const Gateway&) = delete;

    // Bind the listening sockets (port 0 picks a free port). Throw std::runtime_error.
    int bind();
    int bind_metrics();  // returns 0 when metrics.port is 0
    void serve();          // blocks until stop()
    void serve_metrics();  // blocks until stop()
    void stop();

    Limiter& limiter();
    // Replaces the user key store (opca-gatewayd reloads auth.key_file on SIGHUP, e.g. after a revoke).
    void reload_users(KeyStore users);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace opca::gateway
