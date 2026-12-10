#pragma once
// Backends (opca-inferd instances, later the review service) and routing between them.
//
// Each backend keeps a pool of keep-alive HTTP(S) connections, a health state fed by an active
// checker (GET /health every health.interval_ms) and by request outcomes, and a count of requests
// in flight. Routing for a role returns the usable backends ordered by tier, then by load:
//   healthy/unknown backends of the lowest tier first, least busy first; a connection failure
//   opens the circuit (the backend is skipped) until a health check succeeds again.
// Backend host names are resolved once at start-up and pinned, so the gateway needs no DNS (and
// no UDP) while serving.

#include "opca/common/metrics.hpp"
#include "opca/gateway/config.hpp"

#include <atomic>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace httplib {
class Client;
}

namespace opca::gateway {

enum class BackendState { Unknown, Healthy, Loading, Down };
const char* state_name(BackendState s);

class Backend {
public:
    Backend(BackendConfig cfg, std::string pinned_ip, int request_timeout_s);
    ~Backend();
    Backend(const Backend&) = delete;
    Backend& operator=(const Backend&) = delete;

    const BackendConfig& config() const { return cfg_; }
    const std::string& name() const { return cfg_.name; }
    bool serves(Role role) const;
    const std::string& api_key() const { return api_key_; }

    // Connection pool. A client that saw an error is dropped instead of returned.
    std::unique_ptr<httplib::Client> acquire();
    void release(std::unique_ptr<httplib::Client> client);
    std::unique_ptr<httplib::Client> make_client(int read_timeout_ms) const;

    BackendState state() const { return state_.load(); }
    void mark(BackendState s);
    void report_success();
    void report_connect_failure();          // opens the circuit at once
    void report_failure(int threshold);     // read/write errors and failed checks: counted

    std::atomic<int> in_flight{0};

private:
    BackendConfig cfg_;
    std::string pinned_ip_;
    int request_timeout_s_;
    std::string api_key_;
    std::atomic<BackendState> state_{BackendState::Unknown};
    std::atomic<int> failures_{0};
    std::mutex pool_mutex_;
    std::vector<std::unique_ptr<httplib::Client>> idle_;
};

class Router {
public:
    Router(const Config& cfg, metrics::Registry& metrics);
    ~Router();

    // Usable backends for a role in the order to try them. Empty when none is usable.
    std::vector<std::shared_ptr<Backend>> candidates(Role role) const;
    // The lowest tier configured for a role (to tell a fallback from the primary).
    int primary_tier(Role role) const;
    bool configured(Role role) const;
    const std::vector<std::shared_ptr<Backend>>& all() const { return backends_; }

    void start_health_checks();
    void stop_health_checks();
    void check_now();  // one round of checks, synchronously (tests, start-up)

    // TCP ports the gateway connects to (for the Landlock rules).
    std::vector<uint16_t> ports() const;

private:
    void check(Backend& b);
    void publish(const Backend& b);

    const Config& cfg_;
    metrics::Registry& metrics_;
    std::vector<std::shared_ptr<Backend>> backends_;
    std::thread health_thread_;
    std::mutex health_mutex_;
    std::condition_variable health_cv_;
    bool stopping_ = false;
};

// Resolves a backend host to one IP address (literal addresses are returned as they are).
// Throws std::runtime_error.
std::string resolve_host(const std::string& host);

}  // namespace opca::gateway
