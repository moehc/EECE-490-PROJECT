// opca-gatewayd: TLS front door for IDEs — authentication, rate limits, routing, audit.

#include "opca/common/keys.hpp"
#include "opca/common/log.hpp"
#include "opca/common/metrics.hpp"
#include "opca/common/sandbox.hpp"
#include "opca/gateway/audit.hpp"
#include "opca/gateway/backends.hpp"
#include "opca/gateway/config.hpp"
#include "opca/gateway/gateway.hpp"

#include <csignal>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include <pthread.h>

namespace {

constexpr const char* kVersion = OPCA_VERSION;

void usage() {
    std::fputs(
        "usage:\n"
        "  opca-gatewayd --config <file.toml> [--debug-log-content <file>]\n"
        "                                         run the gateway; --debug-log-content also writes request and\n"
        "                                         response bodies to <file> (debugging only: it records code)\n"
        "  opca-gatewayd --check-config <file.toml>\n"
        "                                         validate a configuration and the files it names, then exit\n"
        "  opca-gatewayd --verify-audit <file>... verify the audit hash chain (rotated files first, live file last)\n"
        "  opca-gatewayd --version\n"
        "signals: SIGTERM/SIGINT stop; SIGHUP reloads auth.key_file (after opca-keys revoke)\n",
        stderr);
}

int check_config(const std::string& path) {
    using namespace opca::gateway;
    const Config cfg = load_config(path);
    int problems = 0;
    auto check_file = [&](const std::string& f, const char* what) {
        if (!f.empty() && !std::filesystem::is_regular_file(f)) {
            std::fprintf(stderr, "missing %s: %s\n", what, f.c_str());
            ++problems;
        }
    };
    check_file(cfg.auth.key_file, "user key file (auth.key_file)");
    check_file(cfg.server.tls.cert_file, "TLS certificate");
    check_file(cfg.server.tls.key_file, "TLS key");
    check_file(cfg.server.tls.client_ca_file, "client CA");
    for (const auto& b : cfg.backends) {
        check_file(b.api_key_file, "backend key file");
        check_file(b.ca_file, "backend CA");
        check_file(b.client_cert_file, "backend client certificate");
        check_file(b.client_key_file, "backend client key");
    }
    if (!cfg.auth.key_file.empty() && problems == 0) opca::KeyStore::load(cfg.auth.key_file);
    const auto audit_dir = std::filesystem::path(cfg.audit.path).parent_path();
    if (!audit_dir.empty() && !std::filesystem::is_directory(audit_dir)) {
        std::fprintf(stderr, "audit directory does not exist: %s\n", audit_dir.string().c_str());
        ++problems;
    }
    std::printf("%s: %zu backend(s), auth %s, %s\n", path.c_str(), cfg.backends.size(),
                cfg.auth.mode == AuthMode::Key        ? "key"
                : cfg.auth.mode == AuthMode::Cert     ? "cert"
                : cfg.auth.mode == AuthMode::KeyOrCert ? "key_or_cert"
                                                       : "key_and_cert",
                problems == 0 ? "ok" : "problems found");
    return problems == 0 ? 0 : 1;
}

int verify(const std::vector<std::string>& files) {
    const auto v = opca::gateway::verify_audit(files);
    if (!v.ok) {
        std::fprintf(stderr, "audit chain BROKEN after %llu good record(s): %s\n", static_cast<unsigned long long>(v.records),
                     v.error.c_str());
        return 1;
    }
    std::printf("audit chain ok: %llu record(s), seq %llu..%llu, last hash %s\n", static_cast<unsigned long long>(v.records),
                static_cast<unsigned long long>(v.first_seq), static_cast<unsigned long long>(v.last_seq), v.last_hash.c_str());
    std::printf("compare the last seq/hash with the newest 'audit anchor' line in the service log to detect a cut tail\n");
    return 0;
}

// Installs the sandbox per security.sandbox. Returns false if the service must not start.
bool harden(const opca::gateway::Config& cfg, const opca::gateway::Router& router) {
    using namespace opca;
    if (cfg.sandbox == sandbox::Mode::Off) {
        OPCA_LOG_WARN("main", "security.sandbox = off: relying on the container network policy alone");
        return true;
    }
    // Landlock first: it applies to this thread and the threads created after it (all of them).
    const auto ll = sandbox::restrict_tcp_ports(router.ports(), {});
    if (ll.installed) OPCA_LOG_INFO("main", "%s", ll.detail.c_str());
    else OPCA_LOG_WARN("main", "Landlock not applied (%s); the seccomp filter and network policy still apply", ll.detail.c_str());

    const bool strict = cfg.sandbox == sandbox::Mode::Strict;
    const auto sc = sandbox::install_network_filter(sandbox::NetPolicy::UnixAndTcp, strict);
    if (sc.installed) {
        OPCA_LOG_INFO("main", "%s: no UDP, raw or netlink sockets", sc.detail.c_str());
        return true;
    }
    if (cfg.sandbox == sandbox::Mode::BestEffort) {
        OPCA_LOG_WARN("main", "seccomp not installed (%s)", sc.detail.c_str());
        return true;
    }
    OPCA_LOG_ERROR("main", "security.sandbox = %s but %s", sandbox::mode_name(cfg.sandbox), sc.detail.c_str());
    return false;
}

int run(const std::string& config_path, const std::string& content_log_path) {
    using namespace opca;
    using namespace opca::gateway;

    sigset_t signals;
    sigemptyset(&signals);
    sigaddset(&signals, SIGINT);
    sigaddset(&signals, SIGTERM);
    sigaddset(&signals, SIGHUP);
    pthread_sigmask(SIG_BLOCK, &signals, nullptr);
    std::signal(SIGPIPE, SIG_IGN);

    const Config cfg = load_config(config_path);
    log::set_level_from_string(cfg.log_level);
    log::set_json(cfg.log_json);
    OPCA_LOG_INFO("main", "opca-gatewayd %s starting with %s", kVersion, config_path.c_str());

    KeyStore users;
    if (!cfg.auth.key_file.empty()) {
        users = KeyStore::load(cfg.auth.key_file);
        OPCA_LOG_INFO("main", "%zu user key(s) loaded", users.size());
    }
    std::unique_ptr<ContentLog> content_log;
    if (!content_log_path.empty()) {
        content_log = std::make_unique<ContentLog>(content_log_path);
        OPCA_LOG_WARN("main", "DEBUG: request and response bodies (source code) are written to %s. Do not run like this "
                      "in production.", content_log_path.c_str());
    }

    AuditLog audit(cfg.audit.path, cfg.audit.max_bytes, cfg.audit.fsync);
    metrics::Registry registry;
    Router router(cfg, registry);  // resolves backend hosts now: no DNS after the sandbox is on
    Gateway gateway(cfg, registry, std::move(users), audit, router, content_log.get());
    const int port = gateway.bind();
    const int metrics_port = gateway.bind_metrics();

    if (!harden(cfg, router)) return 1;

    router.check_now();
    router.start_health_checks();
    std::thread http([&] { gateway.serve(); });
    std::thread metrics_http;
    if (metrics_port > 0) metrics_http = std::thread([&] { gateway.serve_metrics(); });
    OPCA_LOG_INFO("main", "listening on %s:%d%s%s", cfg.server.host.c_str(), port, cfg.server.tls.enabled ? " with TLS" : " (plaintext, loopback)",
                  metrics_port > 0 ? (", metrics on " + cfg.metrics.host + ":" + std::to_string(metrics_port)).c_str() : "");

    while (true) {
        int sig = 0;
        sigwait(&signals, &sig);
        if (sig == SIGHUP) {
            if (cfg.auth.key_file.empty()) continue;
            try {
                auto fresh = KeyStore::load(cfg.auth.key_file);
                const size_t n = fresh.size();
                gateway.reload_users(std::move(fresh));
                OPCA_LOG_INFO("main", "reloaded %s: %zu user key(s)", cfg.auth.key_file.c_str(), n);
            } catch (const std::exception& e) {
                OPCA_LOG_ERROR("main", "reload failed, keeping the old keys: %s", e.what());
            }
            continue;
        }
        OPCA_LOG_INFO("main", "signal %d: shutting down", sig);
        break;
    }
    gateway.stop();
    http.join();
    if (metrics_http.joinable()) metrics_http.join();
    router.stop_health_checks();
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc >= 2 && std::strcmp(argv[1], "--version") == 0) {
            std::printf("opca-gatewayd %s\n", kVersion);
            return 0;
        }
        if (argc == 3 && std::strcmp(argv[1], "--config") == 0) return run(argv[2], {});
        if (argc == 5 && std::strcmp(argv[1], "--config") == 0 && std::strcmp(argv[3], "--debug-log-content") == 0) {
            return run(argv[2], argv[4]);
        }
        if (argc == 3 && std::strcmp(argv[1], "--check-config") == 0) return check_config(argv[2]);
        if (argc >= 3 && std::strcmp(argv[1], "--verify-audit") == 0) {
            return verify(std::vector<std::string>(argv + 2, argv + argc));
        }
        usage();
        return 2;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "opca-gatewayd: %s\n", e.what());
        return 1;
    }
}
