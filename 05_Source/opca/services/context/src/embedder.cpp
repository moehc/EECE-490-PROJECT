#include "opca/context/embedder.hpp"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <sys/stat.h>

#include <cctype>
#include <cmath>
#include <fstream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace opca::context {

namespace {

using json = nlohmann::json;

uint64_t fnv1a(std::string_view s) {
    uint64_t h = 1469598103934665603ull;
    for (unsigned char c : s) {
        h ^= c;
        h *= 1099511628211ull;
    }
    return h;
}

// Words too common in code or English to say anything about relevance.
bool stopword(const std::string& w) {
    static const char* const words[] = {
        "the", "an", "and", "or", "of", "to", "in", "for", "with", "on", "at", "by", "is", "it", "this", "that", "be",
        "as", "if", "else", "return", "int", "const", "void", "auto", "std", "static", "struct", "class", "public",
        "private", "protected", "include", "define", "true", "false", "null", "nullptr", "self", "def", "var", "let",
        "function", "import", "from", "new", "size", "not", "do", "while", "char", "bool", "float", "double", "unsigned",
        "long", "inline", "virtual", "override", "template", "typename", "namespace", "using", "case", "break", "default",
        "pass", "none", "export", "async", "await", "end", "are", "can", "use", "get", "set", "all", "any", "has"};
    for (const char* s : words) {
        if (w == s) return true;
    }
    return false;
}

class LexicalEmbedder final : public Embedder {
public:
    explicit LexicalEmbedder(int dims) : dims_(dims) {}
    std::vector<std::vector<float>> embed(const std::vector<std::string>& texts, bool) override {
        std::vector<std::vector<float>> out;
        out.reserve(texts.size());
        for (const auto& t : texts) {
            std::unordered_map<std::string, int> tf;
            for (auto& w : subwords(t)) {
                if (w.size() >= 2 && !stopword(w)) ++tf[w];
            }
            std::vector<float> v(static_cast<size_t>(dims_), 0.0f);
            for (const auto& [w, n] : tf) {
                const uint64_t h = fnv1a(w);
                const size_t idx = static_cast<size_t>(h % static_cast<uint64_t>(dims_));
                const float sign = (h >> 63) ? -1.0f : 1.0f;
                v[idx] += sign * (1.0f + std::log(static_cast<float>(n)));
            }
            normalize(v);
            out.push_back(std::move(v));
        }
        return out;
    }
    std::string signature() override { return "lexical-v2"; }
    int dims() override { return dims_; }

private:
    int dims_;
};

std::string read_secret(const std::string& path) {
    if (path.empty()) return {};
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot read " + path);
    std::stringstream ss;
    ss << in.rdbuf();
    std::string s = ss.str();
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.pop_back();
    return s;
}

class ServiceEmbedder final : public Embedder {
public:
    explicit ServiceEmbedder(const Config::Embeddings& cfg) : cfg_(cfg), key_(read_secret(cfg.api_key_file)) {}

    std::vector<std::vector<float>> embed(const std::vector<std::string>& texts, bool query) override {
        std::vector<std::vector<float>> out;
        for (size_t i = 0; i < texts.size(); i += static_cast<size_t>(cfg_.batch)) {
            const size_t n = std::min(texts.size() - i, static_cast<size_t>(cfg_.batch));
            json input = json::array();
            for (size_t j = 0; j < n; ++j) input.push_back(query ? cfg_.query_instruction + texts[i + j] : texts[i + j]);
            auto part = call(input, query);
            for (auto& v : part) out.push_back(std::move(v));
        }
        return out;
    }

    std::string signature() override {
        probe();
        return signature_;
    }
    int dims() override {
        probe();
        return dims_;
    }

private:
    void probe() {
        std::lock_guard lock(probe_mutex_);
        if (dims_ > 0) return;
        const auto v = call(json::array({"int main() { return 0; }"}), true);
        dims_ = static_cast<int>(v.at(0).size());
    }

    std::unique_ptr<httplib::Client> client(int timeout_ms) const {
        auto c = std::make_unique<httplib::Client>(cfg_.url);
        if (!cfg_.ca_file.empty()) c->set_ca_cert_path(cfg_.ca_file);
        if (cfg_.url.rfind("https://", 0) == 0) c->enable_server_certificate_verification(true);
        c->set_connection_timeout(std::chrono::milliseconds(2000));
        c->set_read_timeout(std::chrono::milliseconds(timeout_ms));
        c->set_keep_alive(true);
        return c;
    }

    std::vector<std::vector<float>> call(const json& input, bool query) {
        json body = {{"input", input}};
        if (!cfg_.model.empty()) body["model"] = cfg_.model;
        httplib::Headers headers;
        if (!key_.empty()) headers.emplace("Authorization", "Bearer " + key_);
        if (!query) headers.emplace("X-OPCA-Priority", "background");
        std::unique_ptr<httplib::Client> c;
        {
            std::lock_guard lock(pool_mutex_);
            if (!pool_.empty()) {
                c = std::move(pool_.back());
                pool_.pop_back();
            }
        }
        if (!c) c = client(cfg_.timeout_ms);
        c->set_read_timeout(std::chrono::milliseconds(query ? cfg_.query_timeout_ms : cfg_.timeout_ms));
        auto res = c->Post("/v1/embeddings", headers, body.dump(), "application/json");
        if (!res) throw std::runtime_error("embedding service unreachable: " + httplib::to_string(res.error()));
        if (res->status != 200) {
            throw std::runtime_error("embedding service answered " + std::to_string(res->status));
        }
        {
            std::lock_guard lock(pool_mutex_);
            if (pool_.size() < 8) pool_.push_back(std::move(c));
        }
        const json j = json::parse(res->body);
        std::vector<std::vector<float>> out(input.size());
        for (const auto& d : j.at("data")) {
            const size_t idx = d.value("index", size_t{0});
            if (idx >= out.size()) throw std::runtime_error("embedding service returned a bad index");
            out[idx] = d.at("embedding").get<std::vector<float>>();
            normalize(out[idx]);
        }
        for (const auto& v : out) {
            if (v.empty()) throw std::runtime_error("embedding service returned too few vectors");
        }
        std::lock_guard lock(sig_mutex_);
        if (signature_.empty()) signature_ = "service:" + j.value("model", std::string("unknown"));
        return out;
    }

    const Config::Embeddings& cfg_;
    std::string key_;
    std::mutex pool_mutex_;
    std::vector<std::unique_ptr<httplib::Client>> pool_;
    std::mutex probe_mutex_;
    std::mutex sig_mutex_;
    std::string signature_;
    int dims_ = 0;
};

}  // namespace

void normalize(std::vector<float>& v) {
    double s = 0;
    for (float x : v) s += static_cast<double>(x) * x;
    if (s <= 0) return;
    const float inv = static_cast<float>(1.0 / std::sqrt(s));
    for (auto& x : v) x *= inv;
}

std::vector<std::string> subwords(std::string_view text) {
    std::vector<std::string> out;
    std::string cur;
    auto flush = [&] {
        if (!cur.empty()) out.push_back(cur);
        cur.clear();
    };
    for (size_t i = 0; i < text.size(); ++i) {
        const auto c = static_cast<unsigned char>(text[i]);
        if (std::isalnum(c)) {
            // camelCase boundary: lower/digit followed by upper, or UPPER followed by Upper+lower (HTTPServer -> http, server)
            if (std::isupper(c) && !cur.empty()) {
                const auto prev = static_cast<unsigned char>(text[i - 1]);
                const bool next_lower = i + 1 < text.size() && std::islower(static_cast<unsigned char>(text[i + 1]));
                if (std::islower(prev) || std::isdigit(prev) || (std::isupper(prev) && next_lower)) flush();
            }
            cur += static_cast<char>(std::tolower(c));
        } else {
            flush();
        }
    }
    flush();
    return out;
}

std::unique_ptr<Embedder> make_lexical_embedder(int dims) { return std::make_unique<LexicalEmbedder>(dims); }

std::unique_ptr<Embedder> make_embedder(const Config& cfg) {
    if (cfg.embeddings.kind == "lexical") return make_lexical_embedder(cfg.embeddings.lexical_dims);
    return std::make_unique<ServiceEmbedder>(cfg.embeddings);
}

}  // namespace opca::context
