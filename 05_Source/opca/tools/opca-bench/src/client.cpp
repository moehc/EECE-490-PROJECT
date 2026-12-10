#include "opca/bench/client.hpp"

#include "opca/common/sse.hpp"

#include <httplib.h>

#include <algorithm>
#include <chrono>
#include <thread>

namespace opca::bench {
namespace {

using json = nlohmann::json;
using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

enum class Kind { Infill, OpenAI };

}  // namespace

struct Client::Impl {
    Endpoint ep;
    std::unique_ptr<httplib::Client> http;
    httplib::Headers headers;

    explicit Impl(const Endpoint& e) : ep(e) {
        if (!ep.client_cert.empty()) {
            http = std::make_unique<httplib::Client>(ep.url, ep.client_cert, ep.client_key);
        } else {
            http = std::make_unique<httplib::Client>(ep.url);
        }
        if (!http->is_valid()) throw std::runtime_error("invalid server URL or client certificate: " + ep.url);
        http->set_keep_alive(true);
        http->set_connection_timeout(10, 0);
        http->set_read_timeout(ep.timeout_s, 0);
        http->set_write_timeout(30, 0);
        if (ep.url.rfind("https://", 0) == 0) {
            if (!ep.ca_file.empty()) http->set_ca_cert_path(ep.ca_file);
            http->enable_server_certificate_verification(!ep.insecure);
        }
        if (!ep.api_key.empty()) headers.emplace("Authorization", "Bearer " + ep.api_key);
    }

    Sample stream_post(const std::string& path, const json& body, int n_predict, Kind kind) {
        Sample s;
        s.n_predict = n_predict;
        const std::string payload = body.dump();
        SseParser parser;
        std::string raw;
        json final_event;
        json usage;
        bool got_final = false;
        double t_first = -1;
        double t_final = 0;
        const auto t0 = Clock::now();

        auto on_event = [&](const std::string& data) {
            const double t = ms_since(t0);
            if (data == "[DONE]") return;
            json j = json::parse(data, nullptr, false);
            if (j.is_discarded()) return;
            if (j.contains("error")) {
                s.error = j["error"].value("message", "error event");
                return;
            }
            if (t_first < 0) {
                t_first = t;
                s.ttft_ms = t;
            }
            if (j.contains("usage") && j["usage"].is_object()) usage = j["usage"];
            bool final = false;
            if (kind == Kind::Infill) {
                final = j.value("stop", false);
            } else if (j.contains("choices") && j["choices"].is_array() && !j["choices"].empty()) {
                final = !j["choices"][0]["finish_reason"].is_null();
            }
            if (final) {
                final_event = std::move(j);
                t_final = t;
                got_final = true;
            }
        };
        auto res = http->Post(
            path, headers, payload.size(),
            [&](size_t offset, size_t length, httplib::DataSink& sink) {
                sink.write(payload.data() + offset, length);
                return true;
            },
            "application/json",
            [&](const char* data, size_t len) {
                if (raw.size() < 65536) raw.append(data, std::min<size_t>(len, 65536 - raw.size()));
                parser.feed(std::string_view(data, len), on_event);
                return true;
            });
        s.total_ms = ms_since(t0);
        if (!res) {
            s.error = httplib::to_string(res.error());
            return s;
        }
        s.status = res->status;
        if (s.status != 200) {
            json j = json::parse(raw, nullptr, false);
            s.error = (!j.is_discarded() && j.contains("error")) ? j["error"].value("message", raw) : raw.substr(0, 200);
            return s;
        }
        if (!s.error.empty()) return s;
        if (!got_final) {
            s.error = "the stream ended without a final event";
            return s;
        }
        const json timings = final_event.value("timings", json::object());
        s.tokens = timings.value("predicted_n", 0);
        s.cached_tokens = timings.value("cache_n", 0);
        s.prompt_tokens = timings.value("prompt_n", 0) + s.cached_tokens;
        s.server_ttft_ms = timings.value("ttft_ms", 0.0);
        s.server_queue_ms = timings.value("queue_ms", 0.0);
        s.server_pre_ms = timings.value("http_pre_ms", 0.0);
        s.server_first_write_ms = timings.value("http_first_write_ms", 0.0);
        if (s.server_first_write_ms > 0) s.outside_server_ms = std::max(0.0, s.ttft_ms - s.server_first_write_ms);
        s.truncated = timings.value("truncated", false);
        s.shrunk = timings.value("shrunk", false);
        if (usage.is_object()) s.tokens = usage.value("completion_tokens", s.tokens);
        // Decode rate from the server's clock (first to last token). The client's clock would be
        // distorted when several events arrive in one network read.
        s.decode_tps = timings.value("predicted_per_second", 0.0);
        if (s.decode_tps <= 0 && s.tokens > 1 && t_final > t_first) {
            s.decode_tps = (s.tokens - 1) * 1000.0 / (t_final - t_first);
        }
        s.total_ms = t_final;
        s.ok = true;
        return s;
    }
};

Client::Client(const Endpoint& ep) : impl_(std::make_unique<Impl>(ep)) {}
Client::~Client() = default;

namespace {

json extra_json(const FimCase& c) {
    json arr = json::array();
    for (const auto& [name, text] : c.extra) arr.push_back({{"filename", name}, {"text", text}});
    return arr;
}

}  // namespace

Sample Client::infill(const FimCase& c, int n_predict, bool ignore_eos) {
    json body = {{"input_prefix", c.prefix},
                 {"input_suffix", c.suffix},
                 {"input_extra", extra_json(c)},
                 {"filename", c.filename},
                 {"n_predict", n_predict},
                 {"stream", true},
                 {"top_k", 40},
                 {"top_p", 0.99},
                 {"samplers", {"top_k", "top_p", "infill"}},
                 {"cache_prompt", true},
                 {"t_max_predict_ms", 1000}};
    if (ignore_eos) body["ignore_eos"] = true;
    else body["n_indent"] = c.n_indent;
    return impl_->stream_post("/infill", body, n_predict, Kind::Infill);
}

Sample Client::fim_completion(const FimCase& c, int n_predict, bool ignore_eos) {
    json body = {{"prompt", c.prefix},
                 {"suffix", c.suffix},
                 {"input_extra", extra_json(c)},
                 {"filename", c.filename},
                 {"max_tokens", n_predict},
                 {"temperature", 0.2},
                 {"stream", true}};
    if (ignore_eos) body["ignore_eos"] = true;
    else body["n_indent"] = c.n_indent;
    return impl_->stream_post("/v1/completions", body, n_predict, Kind::OpenAI);
}

Sample Client::chat(const std::string& user_prompt, int n_predict, bool ignore_eos) {
    json body = {{"messages", {{{"role", "system"}, {"content", "You are a concise senior software engineer."}},
                               {{"role", "user"}, {"content", user_prompt}}}},
                 {"max_tokens", n_predict},
                 {"stream", true},
                 {"stream_options", {{"include_usage", true}}}};
    if (ignore_eos) body["ignore_eos"] = true;
    return impl_->stream_post("/v1/chat/completions", body, n_predict, Kind::OpenAI);
}

Sample Client::embed(const std::vector<std::string>& inputs) {
    Sample s;
    const auto t0 = Clock::now();
    const json body = {{"input", inputs}};
    auto res = impl_->http->Post("/v1/embeddings", impl_->headers, body.dump(), "application/json");
    s.total_ms = ms_since(t0);
    s.ttft_ms = s.total_ms;
    if (!res) {
        s.error = httplib::to_string(res.error());
        return s;
    }
    s.status = res->status;
    json j = json::parse(res->body, nullptr, false);
    if (s.status != 200 || j.is_discarded()) {
        s.error = (!j.is_discarded() && j.contains("error")) ? j["error"].value("message", "") : res->body.substr(0, 200);
        return s;
    }
    s.prompt_tokens = j.value("usage", json::object()).value("prompt_tokens", 0);
    s.ok = j.value("data", json::array()).size() == inputs.size();
    if (!s.ok) s.error = "wrong number of embeddings";
    return s;
}

bool Client::wait_ready(int timeout_s, std::string& detail) {
    const auto deadline = Clock::now() + std::chrono::seconds(timeout_s);
    while (Clock::now() < deadline) {
        auto res = impl_->http->Get("/health");
        if (res && res->status == 200) return true;
        detail = res ? "health returned " + std::to_string(res->status) : httplib::to_string(res.error());
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
    }
    return false;
}

std::pair<int, std::string> Client::get(const std::string& path) {
    auto res = impl_->http->Get(path, impl_->headers);
    if (!res) return {0, httplib::to_string(res.error())};
    return {res->status, res->body};
}

}  // namespace opca::bench
