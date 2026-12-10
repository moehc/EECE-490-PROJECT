#include "opca/gateway/proxy.hpp"

#include "opca/gateway/backends.hpp"

#include <httplib.h>
#include <nlohmann/json.hpp>

namespace opca::gateway {

namespace {

int int_or(const nlohmann::json& j, const char* key, int fallback) {
    const auto it = j.find(key);
    return it != j.end() && it->is_number_integer() ? it->get<int>() : fallback;
}

}  // namespace

void Usage::absorb(const nlohmann::json& j) {
    if (!j.is_object()) return;
    if (const auto u = j.find("usage"); u != j.end() && u->is_object()) {
        prompt = int_or(*u, "prompt_tokens", prompt);
        completion = int_or(*u, "completion_tokens", completion);
        if (const auto d = u->find("prompt_tokens_details"); d != u->end() && d->is_object()) {
            cached = int_or(*d, "cached_tokens", cached);
        }
    }
    if (const auto t = j.find("timings"); t != j.end() && t->is_object()) {
        const int evaluated = int_or(*t, "prompt_n", -1);
        const int cache = int_or(*t, "cache_n", -1);
        if (evaluated >= 0 && cache >= 0 && prompt < 0) prompt = evaluated + cache;
        if (cache >= 0 && cached < 0) cached = cache;
        if (completion < 0) completion = int_or(*t, "predicted_n", completion);
    }
    if (j.contains("tokens_predicted")) {  // llama.cpp /infill
        completion = int_or(j, "tokens_predicted", completion);
        prompt = int_or(j, "tokens_evaluated", prompt);
        cached = int_or(j, "tokens_cached", cached);
    }
}

void StreamUsage::feed(std::string_view chunk) {
    parser_.feed(chunk, [this](const std::string& data) {
        const bool has_counts = data.find("\"timings\"") != std::string::npos ||
                                data.find("\"usage\"") != std::string::npos ||
                                data.find("\"tokens_predicted\"") != std::string::npos;
        if (!has_counts) return;  // ordinary token events carry no counts; skip parsing them
        try {
            usage_.absorb(nlohmann::json::parse(data));
        } catch (const nlohmann::json::exception&) {
        }
    });
}

// ---- UpstreamCall ----

UpstreamCall::UpstreamCall(std::shared_ptr<Backend> backend, std::unique_ptr<httplib::Request> request,
                           size_t max_buffered)
    : backend_(std::move(backend)), request_(std::move(request)), max_buffered_(max_buffered) {
    client_ = backend_->acquire();
    backend_->in_flight.fetch_add(1);
    worker_ = std::thread([this] { run(); });
}

UpstreamCall::~UpstreamCall() {
    cancel();
    // A cancel that lands just before the worker enters send() is reset by send(); keep stopping
    // the socket until the worker is out.
    {
        std::unique_lock lock(mutex_);
        while (!done_) {
            if (client_) client_->stop();
            cv_.wait_for(lock, std::chrono::milliseconds(20));
        }
    }
    if (worker_.joinable()) worker_.join();
}

void UpstreamCall::run() {
    httplib::Request& req = *request_;
    req.response_handler = [this](const httplib::Response& r) {
        {
            std::lock_guard lock(mutex_);
            head_.status = r.status;
            head_.content_type = r.get_header_value("Content-Type");
            head_.retry_after = r.get_header_value("Retry-After");
            head_ready_ = true;
        }
        cv_.notify_all();
        return !cancelled_.load();
    };
    req.content_receiver = [this](const char* data, size_t n, size_t, size_t) {
        if (cancelled_.load()) return false;
        {
            std::lock_guard lock(mutex_);
            if (buffered_ + n > max_buffered_) {
                overflow_ = true;
                return false;
            }
            chunks_.emplace_back(data, n);
            buffered_ += n;
        }
        cv_.notify_all();
        return true;
    };

    httplib::Response res;
    httplib::Error err = httplib::Error::Canceled;
    bool ok = false;
    if (!cancelled_.load()) ok = client_->send(req, res, err);

    std::unique_ptr<httplib::Client> client;
    {
        std::lock_guard lock(mutex_);
        done_ = true;
        error_ = ok ? 0 : static_cast<int>(err);
        if (overflow_) error_ = static_cast<int>(httplib::Error::Read);
        client = std::move(client_);
    }
    cv_.notify_all();
    backend_->in_flight.fetch_sub(1);
    if (ok && !cancelled_.load()) backend_->release(std::move(client));  // healthy keep-alive connection
}

UpstreamCall::Wait UpstreamCall::wait_head(std::chrono::milliseconds step) {
    std::unique_lock lock(mutex_);
    return cv_.wait_for(lock, step, [this] { return head_ready_ || done_; }) ? Wait::Ready : Wait::Timeout;
}

bool UpstreamCall::has_head() const {
    std::lock_guard lock(mutex_);
    return head_ready_;
}

UpstreamCall::Head UpstreamCall::head() const {
    std::lock_guard lock(mutex_);
    return head_;
}

std::optional<std::string> UpstreamCall::next_chunk(std::chrono::milliseconds step) {
    std::unique_lock lock(mutex_);
    if (!cv_.wait_for(lock, step, [this] { return !chunks_.empty() || done_; })) return std::nullopt;
    if (chunks_.empty()) return std::nullopt;
    std::string c = std::move(chunks_.front());
    chunks_.pop_front();
    buffered_ -= c.size();
    return c;
}

bool UpstreamCall::finished() const {
    std::lock_guard lock(mutex_);
    return done_ && chunks_.empty();
}

bool UpstreamCall::failed() const {
    std::lock_guard lock(mutex_);
    return done_ && error_ != 0 && !cancelled_.load();
}

bool UpstreamCall::connect_failed() const {
    std::lock_guard lock(mutex_);
    if (!done_ || head_ready_ || cancelled_.load()) return false;
    const auto e = static_cast<httplib::Error>(error_);
    return e == httplib::Error::Connection || e == httplib::Error::ConnectionTimeout || e == httplib::Error::SSLConnection ||
           e == httplib::Error::SSLServerVerification || e == httplib::Error::SSLServerHostnameVerification;
}

std::string UpstreamCall::error_text() const {
    std::lock_guard lock(mutex_);
    if (overflow_) return "response too large";
    return httplib::to_string(static_cast<httplib::Error>(error_));
}

void UpstreamCall::cancel() {
    if (cancelled_.exchange(true)) return;
    std::lock_guard lock(mutex_);
    if (client_ && !done_) client_->stop();
}

}  // namespace opca::gateway
