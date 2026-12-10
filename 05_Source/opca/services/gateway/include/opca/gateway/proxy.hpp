#pragma once
// One request forwarded to one backend. The upstream exchange runs on its own thread so the
// gateway can (a) learn the status before committing to a response, (b) stream the body as it
// arrives and (c) abort it the moment the developer's IDE disconnects: cancel() shuts the
// upstream socket, which opca-inferd sees as a disconnect and cancels the generation.

#include "opca/common/sse.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>

#include <nlohmann/json_fwd.hpp>

namespace httplib {
class Client;
struct Request;
}  // namespace httplib

namespace opca::gateway {

class Backend;

// Token counts and backend timings found in a response (OpenAI "usage", llama.cpp "timings" and
// infill "tokens_*" fields). -1 = not reported.
struct Usage {
    int prompt = -1;
    int completion = -1;
    int cached = -1;
    void absorb(const nlohmann::json& j);
};

// Feeds a text/event-stream body and keeps the last usage it saw.
class StreamUsage {
public:
    void feed(std::string_view chunk);
    const Usage& usage() const { return usage_; }

private:
    SseParser parser_;
    Usage usage_;
};

class UpstreamCall {
public:
    using Clock = std::chrono::steady_clock;

    struct Head {
        int status = 0;
        std::string content_type;
        std::string retry_after;
    };

    // Starts the exchange at once. `request` must have method, path, headers and body set.
    UpstreamCall(std::shared_ptr<Backend> backend, std::unique_ptr<httplib::Request> request, size_t max_buffered);
    ~UpstreamCall();  // cancels if still running, then joins
    UpstreamCall(const UpstreamCall&) = delete;
    UpstreamCall& operator=(const UpstreamCall&) = delete;

    enum class Wait { Ready, Timeout };
    // Waits up to `step` for the response head (or the end of the exchange).
    Wait wait_head(std::chrono::milliseconds step);
    bool has_head() const;
    Head head() const;

    // Next body chunk; nullopt if none arrived within `step` (check finished()).
    std::optional<std::string> next_chunk(std::chrono::milliseconds step);
    bool finished() const;          // the exchange ended and every chunk was taken
    bool failed() const;            // ended with a transport error (not a cancel)
    bool connect_failed() const;    // the error happened before any response (connection refused, timeout)
    std::string error_text() const;

    void cancel();
    Backend& backend() { return *backend_; }
    const std::shared_ptr<Backend>& backend_ptr() const { return backend_; }

private:
    void run();

    std::shared_ptr<Backend> backend_;
    std::unique_ptr<httplib::Request> request_;
    std::unique_ptr<httplib::Client> client_;
    size_t max_buffered_;

    mutable std::mutex mutex_;
    std::condition_variable cv_;
    bool head_ready_ = false;
    Head head_;
    std::deque<std::string> chunks_;
    size_t buffered_ = 0;
    bool done_ = false;
    bool overflow_ = false;
    int error_ = 0;  // httplib::Error
    std::atomic<bool> cancelled_{false};
    std::thread worker_;
};

}  // namespace opca::gateway
