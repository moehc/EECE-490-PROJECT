#pragma once
// HTTP(S) front of opca-reviewd (behind the gateway, role "review").
//   POST /v1/review                {"files": [{"path", "content"}], "diff"?, "options"?: {"llm", "analyzers",
//                                  "format": "json"|"sarif", "async"}}. Answers 200 with the report, or
//                                  202 {"id", "status", "url"} for requests above review.sync_max_bytes
//                                  (or "async": true). Accept: application/sarif+json selects SARIF too.
//   GET  /v1/review/jobs/<id>      {"id", "status": queued|running|done|failed, "result"?} (?format=sarif)
//   GET  /v1/review/rules          the built-in rules
//   GET  /health, GET /metrics
// Code is never logged.

#include "opca/common/keys.hpp"
#include "opca/common/metrics.hpp"
#include "opca/review/config.hpp"
#include "opca/review/review.hpp"

#include <memory>

namespace opca::review {

class Server {
public:
    Server(const Config& cfg, Reviewer& reviewer, metrics::Registry& metrics, KeyStore keys);
    ~Server();
    Server(const Server&) = delete;
    Server& operator=(const Server&) = delete;

    int bind();
    void serve();
    void stop();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace opca::review
