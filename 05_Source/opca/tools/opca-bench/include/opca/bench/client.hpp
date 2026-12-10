#pragma once
// HTTP client for the benchmark: streams a request and measures it from the client side.
// One Client per thread (keep-alive connection).

#include "opca/bench/report.hpp"

#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace opca::bench {

struct Endpoint {
    std::string url = "http://127.0.0.1:8081";  // scheme://host:port
    std::string api_key;
    std::string ca_file;      // https: verify the server against this CA (default: system store)
    bool insecure = false;    // https: skip verification (test setups only)
    std::string client_cert;  // mTLS
    std::string client_key;
    int timeout_s = 120;
};

struct FimCase {
    std::string filename;
    std::string prefix;
    std::string suffix;
    std::vector<std::pair<std::string, std::string>> extra;  // (filename, text)
    int n_indent = 0;
};

class Client {
public:
    explicit Client(const Endpoint& ep);
    ~Client();
    Client(const Client&) = delete;
    Client& operator=(const Client&) = delete;

    // Inline completion through llama.cpp's /infill (what llama.vscode uses), or through
    // /v1/completions with "suffix" (OpenAI style, Continue). Streamed.
    Sample infill(const FimCase& c, int n_predict, bool ignore_eos);
    Sample fim_completion(const FimCase& c, int n_predict, bool ignore_eos);
    // One chat turn, streamed with include_usage.
    Sample chat(const std::string& user_prompt, int n_predict, bool ignore_eos);
    // One embeddings request (not streamed); prompt_tokens carries the input token count.
    Sample embed(const std::vector<std::string>& inputs);

    // Polls GET /health until it returns 200 or timeout_s passes.
    bool wait_ready(int timeout_s, std::string& detail);
    // GET path; returns status and body.
    std::pair<int, std::string> get(const std::string& path);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace opca::bench
