// opca-inferd: on-prem inference service (inline completion, chat, embeddings) on llama.cpp.

#include "opca/common/log.hpp"
#include "opca/common/metrics.hpp"
#include "opca/common/keys.hpp"
#include "opca/inferd/config.hpp"
#include "opca/inferd/engine.hpp"
#include "opca/common/sandbox.hpp"
#include "opca/inferd/server.hpp"

#include <csignal>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <string>
#include <thread>

#include <pthread.h>

namespace {

constexpr const char* kVersion = OPCA_VERSION;

void usage() {
    std::fputs(
        "usage:\n"
        "  opca-inferd --config <file.toml>            run the service\n"
        "  opca-inferd --check-config <file.toml>      validate a configuration and exit\n"
        "  opca-inferd --new-key <client> [--forward-scope]\n"
        "                                              create an API key; prints the key and its key-file line\n"
        "  opca-inferd --hash-key <client> [--forward-scope]\n"
        "                                              key-file line for a key read from stdin\n"
        "  opca-inferd --version\n",
        stderr);
}

bool is_loopback(const std::string& host) { return host == "127.0.0.1" || host == "::1" || host == "localhost"; }

int check_config(const std::string& path) {
    using namespace opca::inferd;
    const Config cfg = load_config(path);
    int problems = 0;
    auto check_file = [&](const std::string& f, const char* what) {
        if (!f.empty() && !std::filesystem::is_regular_file(f)) {
            std::fprintf(stderr, "missing %s: %s\n", what, f.c_str());
            ++problems;
        }
    };
    for (const auto& m : cfg.models) {
        check_file(m.path, "model file");
        for (const auto& l : m.lora) check_file(l.path, "LoRA adapter");
    }
    check_file(cfg.server.api_key_file, "API key file");
    check_file(cfg.server.tls.cert_file, "TLS certificate");
    check_file(cfg.server.tls.key_file, "TLS key");
    check_file(cfg.server.tls.client_ca_file, "TLS client CA");
    if (!cfg.server.api_key_file.empty() && problems == 0) opca::KeyStore::load(cfg.server.api_key_file);
    std::printf("%s: %zu model(s), %s\n", path.c_str(), cfg.models.size(), problems == 0 ? "ok" : "problems found");
    return problems == 0 ? 0 : 1;
}

int run(const std::string& config_path) {
    using namespace opca;
    using namespace opca::inferd;

    // Signals are handled by sigwait in this thread; every thread started below inherits the mask.
    sigset_t signals;
    sigemptyset(&signals);
    sigaddset(&signals, SIGINT);
    sigaddset(&signals, SIGTERM);
    pthread_sigmask(SIG_BLOCK, &signals, nullptr);
    std::signal(SIGPIPE, SIG_IGN);

    const Config cfg = load_config(config_path);
    log::set_level_from_string(cfg.log_level);
    log::set_json(cfg.log_json);
    OPCA_LOG_INFO("main", "opca-inferd %s starting with %s", kVersion, config_path.c_str());

    KeyStore keys;
    if (!cfg.server.api_key_file.empty()) {
        keys = KeyStore::load(cfg.server.api_key_file);
        OPCA_LOG_INFO("main", "API key authentication on (%zu keys)", keys.size());
    } else if (!is_loopback(cfg.server.host)) {
        OPCA_LOG_WARN("main", "no API keys configured and listening on %s: any host that can reach the port can use it",
                      cfg.server.host.c_str());
    }

    metrics::Registry registry;
    Engine engine(cfg, registry);
    Server server(cfg, engine, registry, std::move(keys));
    const int port = server.bind();

    // Outbound network access is blocked before any model file is parsed.
    if (cfg.seccomp != SeccompMode::Off) {
        const auto r = sandbox::install_network_filter(sandbox::NetPolicy::UnixOnly, cfg.seccomp == SeccompMode::Strict);
        if (r.installed) {
            OPCA_LOG_INFO("main", "%s: no outbound sockets can be created", r.detail.c_str());
        } else if (cfg.seccomp == SeccompMode::Required || cfg.seccomp == SeccompMode::Strict) {
            OPCA_LOG_ERROR("main", "security.seccomp = %s but %s", sandbox::mode_name(cfg.seccomp), r.detail.c_str());
            return 1;
        } else {
            OPCA_LOG_WARN("main", "seccomp not installed (%s); relying on the container network policy", r.detail.c_str());
        }
    }

    std::thread http([&] { server.serve(); });
    OPCA_LOG_INFO("main", "listening on %s:%d%s (health: 503 until models are loaded)", cfg.server.host.c_str(), port,
                  cfg.server.tls.enabled ? " with TLS" : "");
    try {
        engine.load();
    } catch (const std::exception& e) {
        OPCA_LOG_ERROR("main", "%s", e.what());
        server.stop();
        http.join();
        return 1;
    }
    engine.start();
    OPCA_LOG_INFO("main", "ready");

    int sig = 0;
    sigwait(&signals, &sig);
    OPCA_LOG_INFO("main", "signal %d: shutting down", sig);
    engine.stop();  // ends open streams with an error event, so HTTP workers finish promptly
    server.stop();
    http.join();
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc >= 2 && std::strcmp(argv[1], "--version") == 0) {
            std::printf("opca-inferd %s\n", kVersion);
            return 0;
        }
        if (argc == 3 && std::strcmp(argv[1], "--config") == 0) return run(argv[2]);
        if (argc == 3 && std::strcmp(argv[1], "--check-config") == 0) return check_config(argv[2]);
        if ((argc == 3 || argc == 4) &&
            (std::strcmp(argv[1], "--new-key") == 0 || std::strcmp(argv[1], "--hash-key") == 0)) {
            const bool forward = argc == 4 && std::strcmp(argv[3], "--forward-scope") == 0;
            if (argc == 4 && !forward) {
                usage();
                return 2;
            }
            std::string key;
            if (std::strcmp(argv[1], "--new-key") == 0) {
                key = opca::generate_key();
                std::printf("key (give to the client, shown once): %s\n", key.c_str());
            } else if (!std::getline(std::cin, key) || key.empty()) {
                std::fputs("expected the key on stdin\n", stderr);
                return 2;
            }
            std::printf("%s\n", opca::key_file_line(key, argv[2], forward).c_str());
            return 0;
        }
        usage();
        return 2;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "opca-inferd: %s\n", e.what());
        return 1;
    }
}
