#include "opca/gateway/backends.hpp"

#include "opca/common/log.hpp"

#include <httplib.h>

#include <arpa/inet.h>
#include <netdb.h>
#include <sys/stat.h>

#include <algorithm>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace opca::gateway {

namespace {

std::string read_key_file(const std::string& path) {
    struct stat st{};
    if (::stat(path.c_str(), &st) != 0) throw std::runtime_error("cannot read backend key file " + path);
    if ((st.st_mode & 0077) != 0) {
        OPCA_LOG_WARN("backends", "%s is readable by group or others; chmod 600 it", path.c_str());
    }
    std::ifstream in(path);
    std::stringstream ss;
    ss << in.rdbuf();
    std::string key = ss.str();
    while (!key.empty() && (key.back() == '\n' || key.back() == '\r' || key.back() == ' ')) key.pop_back();
    if (key.empty()) throw std::runtime_error("backend key file " + path + " is empty");
    return key;
}

bool is_ip_literal(const std::string& host) {
    unsigned char buf[sizeof(in6_addr)];
    return ::inet_pton(AF_INET, host.c_str(), buf) == 1 || ::inet_pton(AF_INET6, host.c_str(), buf) == 1;
}

}  // namespace

const char* state_name(BackendState s) {
    switch (s) {
        case BackendState::Unknown: return "unknown";
        case BackendState::Healthy: return "healthy";
        case BackendState::Loading: return "loading";
        case BackendState::Down: return "down";
    }
    return "?";
}

std::string resolve_host(const std::string& host) {
    if (is_ip_literal(host)) return host;
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    addrinfo* res = nullptr;
    const int rc = ::getaddrinfo(host.c_str(), nullptr, &hints, &res);
    if (rc != 0 || !res) throw std::runtime_error("cannot resolve backend host " + host + ": " + gai_strerror(rc));
    char buf[INET6_ADDRSTRLEN] = {0};
    std::string ip;
    for (addrinfo* a = res; a && ip.empty(); a = a->ai_next) {
        if (a->ai_family == AF_INET) {
            ::inet_ntop(AF_INET, &reinterpret_cast<sockaddr_in*>(a->ai_addr)->sin_addr, buf, sizeof buf);
            ip = buf;
        }
    }
    for (addrinfo* a = res; a && ip.empty(); a = a->ai_next) {
        if (a->ai_family == AF_INET6) {
            ::inet_ntop(AF_INET6, &reinterpret_cast<sockaddr_in6*>(a->ai_addr)->sin6_addr, buf, sizeof buf);
            ip = buf;
        }
    }
    ::freeaddrinfo(res);
    if (ip.empty()) throw std::runtime_error("backend host " + host + " has no IPv4 or IPv6 address");
    return ip;
}

// ---- Backend ----

Backend::Backend(BackendConfig cfg, std::string pinned_ip, int request_timeout_s)
    : cfg_(std::move(cfg)), pinned_ip_(std::move(pinned_ip)), request_timeout_s_(request_timeout_s) {
    if (!cfg_.api_key_file.empty()) api_key_ = read_key_file(cfg_.api_key_file);
    // Fail at start-up, not on the first request, if TLS material is unusable.
    if (cfg_.scheme == "https") {
        auto probe = make_client(1000);
        if (!probe->is_valid()) {
            throw std::runtime_error("backend " + cfg_.name + ": cannot set up TLS (check ca_file and client certificate)");
        }
    }
}

Backend::~Backend() = default;

bool Backend::serves(Role role) const { return std::find(cfg_.roles.begin(), cfg_.roles.end(), role) != cfg_.roles.end(); }

std::unique_ptr<httplib::Client> Backend::make_client(int read_timeout_ms) const {
    const std::string base = cfg_.scheme + "://" + (cfg_.host.find(':') != std::string::npos ? "[" + cfg_.host + "]" : cfg_.host) +
                             ":" + std::to_string(cfg_.port);
    std::unique_ptr<httplib::Client> c;
    if (!cfg_.client_cert_file.empty()) {
        c = std::make_unique<httplib::Client>(base, cfg_.client_cert_file, cfg_.client_key_file);
    } else {
        c = std::make_unique<httplib::Client>(base);
    }
    if (cfg_.scheme == "https") {
        if (!cfg_.ca_file.empty()) c->set_ca_cert_path(cfg_.ca_file);
        c->enable_server_certificate_verification(true);
        c->enable_server_hostname_verification(true);
    }
    // Always map, even for literal addresses: httplib then skips name resolution entirely.
    if (!pinned_ip_.empty()) c->set_direct_hostname_addr_map({{cfg_.host, pinned_ip_}});
    c->set_keep_alive(true);
    c->set_follow_location(false);
    c->set_decompress(false);
    c->set_connection_timeout(std::chrono::milliseconds(cfg_.connect_timeout_ms));
    c->set_read_timeout(std::chrono::milliseconds(read_timeout_ms));
    c->set_write_timeout(std::chrono::seconds(30));
    return c;
}

std::unique_ptr<httplib::Client> Backend::acquire() {
    {
        std::lock_guard lock(pool_mutex_);
        if (!idle_.empty()) {
            auto c = std::move(idle_.back());
            idle_.pop_back();
            return c;
        }
    }
    return make_client(request_timeout_s_ * 1000);
}

void Backend::release(std::unique_ptr<httplib::Client> client) {
    if (!client) return;
    std::lock_guard lock(pool_mutex_);
    if (idle_.size() < 256) idle_.push_back(std::move(client));
}

void Backend::mark(BackendState s) {
    const BackendState old = state_.exchange(s);
    if (old != s) {
        if (s == BackendState::Down) {
            OPCA_LOG_WARN("backends", "%s: %s -> down", cfg_.name.c_str(), state_name(old));
        } else {
            OPCA_LOG_INFO("backends", "%s: %s -> %s", cfg_.name.c_str(), state_name(old), state_name(s));
        }
    }
    if (s == BackendState::Down) {
        std::lock_guard lock(pool_mutex_);
        idle_.clear();  // stale connections to a dead process
    }
}

void Backend::report_success() {
    failures_.store(0);
    BackendState expected = BackendState::Unknown;
    state_.compare_exchange_strong(expected, BackendState::Healthy);
}

void Backend::report_connect_failure() {
    failures_.fetch_add(1);
    mark(BackendState::Down);
}

void Backend::report_failure(int threshold) {
    if (failures_.fetch_add(1) + 1 >= threshold) mark(BackendState::Down);
}

// ---- Router ----

Router::Router(const Config& cfg, metrics::Registry& metrics) : cfg_(cfg), metrics_(metrics) {
    for (const auto& bc : cfg.backends) {
        const std::string ip = resolve_host(bc.host);
        if (ip != bc.host) OPCA_LOG_INFO("backends", "%s: %s pinned to %s", bc.name.c_str(), bc.host.c_str(), ip.c_str());
        backends_.push_back(std::make_shared<Backend>(bc, ip, cfg.server.request_timeout_s));
        publish(*backends_.back());
    }
}

Router::~Router() { stop_health_checks(); }

bool Router::configured(Role role) const {
    return std::any_of(backends_.begin(), backends_.end(), [role](const auto& b) { return b->serves(role); });
}

int Router::primary_tier(Role role) const {
    int tier = -1;
    for (const auto& b : backends_) {
        if (b->serves(role) && (tier < 0 || b->config().tier < tier)) tier = b->config().tier;
    }
    return tier;
}

std::vector<std::shared_ptr<Backend>> Router::candidates(Role role) const {
    std::vector<std::shared_ptr<Backend>> out;
    for (const auto& b : backends_) {
        const auto s = b->state();
        if (b->serves(role) && (s == BackendState::Healthy || s == BackendState::Unknown)) out.push_back(b);
    }
    std::stable_sort(out.begin(), out.end(), [](const auto& a, const auto& b) {
        if (a->config().tier != b->config().tier) return a->config().tier < b->config().tier;
        // Known-good before unknown, then least busy.
        const bool ah = a->state() == BackendState::Healthy;
        const bool bh = b->state() == BackendState::Healthy;
        if (ah != bh) return ah;
        return a->in_flight.load() < b->in_flight.load();
    });
    return out;
}

std::vector<uint16_t> Router::ports() const {
    std::vector<uint16_t> p;
    for (const auto& b : backends_) {
        const auto port = static_cast<uint16_t>(b->config().port);
        if (std::find(p.begin(), p.end(), port) == p.end()) p.push_back(port);
    }
    return p;
}

void Router::publish(const Backend& b) {
    metrics_.gauge("opca_gateway_backend_up", "1 when the backend passes health checks", {{"backend", b.name()}})
        .set(b.state() == BackendState::Healthy ? 1.0 : 0.0);
}

void Router::check(Backend& b) {
    auto client = b.make_client(cfg_.health.timeout_ms);
    client->set_connection_timeout(std::chrono::milliseconds(cfg_.health.timeout_ms));
    client->set_keep_alive(false);
    const auto res = client->Get("/health");
    if (!res) {
        if (res.error() == httplib::Error::Connection || res.error() == httplib::Error::ConnectionTimeout) {
            b.report_connect_failure();
        } else {
            b.report_failure(cfg_.health.failure_threshold);
        }
    } else if (res->status == 200) {
        b.report_success();
        b.mark(BackendState::Healthy);
    } else if (res->status == 503) {
        b.mark(BackendState::Loading);  // up, models not loaded yet
    } else {
        b.report_failure(cfg_.health.failure_threshold);
    }
    publish(b);
}

void Router::check_now() {
    for (const auto& b : backends_) check(*b);
}

void Router::start_health_checks() {
    if (health_thread_.joinable()) return;
    stopping_ = false;
    health_thread_ = std::thread([this] {
        while (true) {
            check_now();
            std::unique_lock lock(health_mutex_);
            if (health_cv_.wait_for(lock, std::chrono::milliseconds(cfg_.health.interval_ms), [this] { return stopping_; })) {
                return;
            }
        }
    });
}

void Router::stop_health_checks() {
    {
        std::lock_guard lock(health_mutex_);
        stopping_ = true;
    }
    health_cv_.notify_all();
    if (health_thread_.joinable()) health_thread_.join();
}

}  // namespace opca::gateway
