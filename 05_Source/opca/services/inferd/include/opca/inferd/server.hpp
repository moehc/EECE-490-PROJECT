#pragma once
// HTTP(S) front of opca-inferd. Endpoints:
//   POST /v1/completions        OpenAI completions; inline completion (FIM) when "suffix" is present
//   POST /infill                llama.cpp infill (llama.vscode)
//   POST /completion            llama.cpp completion (Continue's llama.cpp provider; FIM prompts recognised)
//   POST /v1/chat/completions   OpenAI chat
//   POST /v1/embeddings         OpenAI embeddings
//   GET  /v1/models             configured models
//   GET  /health                200 when models are loaded, 503 while loading (no auth)
//   GET  /metrics               Prometheus text format (no auth)
// Streaming responses use server-sent events. A client that disconnects cancels its request.
// Request and response bodies are never logged.

#include "opca/common/metrics.hpp"
#include "opca/common/keys.hpp"
#include "opca/inferd/config.hpp"
#include "opca/inferd/engine.hpp"

#include <memory>

namespace opca::inferd {

class Server {
public:
    Server(const Config& cfg, Engine& engine, metrics::Registry& metrics, KeyStore keys);
    ~Server();
    Server(const Server&) = delete;
    Server& operator=(const Server&) = delete;

    // Binds the listening socket (port 0 picks a free port). Returns the port. Throws std::runtime_error.
    int bind();
    // Accepts connections until stop(); blocks.
    void serve();
    void stop();
    bool running() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace opca::inferd
