#pragma once
// HTTP(S) front of opca-contextd. The gateway is the only intended client (with a forward-scope key
// naming the developer in X-OPCA-Scope); admins use the status and reindex endpoints directly.
//   POST /v1/context/augment    body: an infill / completions / chat request; X-OPCA-Endpoint says
//                               which. 200 + the request with repository context added, or 204 when
//                               there is nothing to add. Never waits on the embedding service for
//                               inline completion.
//   POST /v1/context/search     {"query", "top_k"?, "repos"?} -> {"data": [{repo, path, start_line,
//                               end_line, symbol, kind, score, text}]}
//   POST /v1/context/continue   Continue's "http" context provider: {"query", "fullInput"} ->
//                               [{"name", "description", "content"}]
//   GET  /v1/context/status     repositories, revisions, index size
//   POST /v1/context/reindex    start an indexing pass now
//   GET  /health, GET /metrics  (no auth)
// Bodies are never logged.

#include "opca/common/keys.hpp"
#include "opca/common/metrics.hpp"
#include "opca/context/config.hpp"
#include "opca/context/indexer.hpp"
#include "opca/context/retriever.hpp"

#include <memory>

namespace opca::context {

class Server {
public:
    Server(const Config& cfg, Retriever& retriever, Indexer& indexer, Store& store, metrics::Registry& metrics, KeyStore keys);
    ~Server();
    Server(const Server&) = delete;
    Server& operator=(const Server&) = delete;

    int bind();
    void serve();
    void stop();
    bool running() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace opca::context
