// opca-contextd: repository index and prompt assembly for inline completion and chat.

#include "opca/common/keys.hpp"
#include "opca/common/log.hpp"
#include "opca/common/metrics.hpp"
#include "opca/common/sandbox.hpp"
#include "opca/context/chunker.hpp"
#include "opca/context/config.hpp"
#include "opca/context/embedder.hpp"
#include "opca/context/indexer.hpp"
#include "opca/context/retriever.hpp"
#include "opca/context/server.hpp"
#include "opca/context/sources.hpp"
#include "opca/context/store.hpp"

#include <csignal>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <thread>

#include <pthread.h>

namespace {

constexpr const char* kVersion = OPCA_VERSION;

void usage() {
    std::fputs(
        "usage:\n"
        "  opca-contextd --config <file.toml>         run the service\n"
        "  opca-contextd --check-config <file.toml>   validate a configuration and the paths it names\n"
        "  opca-contextd --chunk <file>               print the chunks of a source file (debugging the chunker)\n"
        "  opca-contextd --version\n",
        stderr);
}

uint16_t port_of(const std::string& url) {
    const auto scheme = url.find("://");
    std::string rest = url.substr(scheme == std::string::npos ? 0 : scheme + 3);
    if (const auto slash = rest.find('/'); slash != std::string::npos) rest.resize(slash);
    const auto colon = rest.rfind(':');
    if (colon == std::string::npos || rest.back() == ']') return url.rfind("https://", 0) == 0 ? 443 : 80;
    return static_cast<uint16_t>(std::stoi(rest.substr(colon + 1)));
}

int check_config(const std::string& path) {
    using namespace opca::context;
    const Config cfg = load_config(path);
    int problems = 0;
    auto check = [&](bool ok, const std::string& what) {
        if (!ok) {
            std::fprintf(stderr, "problem: %s\n", what.c_str());
            ++problems;
        }
    };
    namespace fs = std::filesystem;
    check(cfg.server.api_key_file.empty() || fs::is_regular_file(cfg.server.api_key_file), "missing " + cfg.server.api_key_file);
    check(cfg.tokenizer.model_path.empty() || fs::is_regular_file(cfg.tokenizer.model_path), "missing " + cfg.tokenizer.model_path);
    check(cfg.embeddings.api_key_file.empty() || fs::is_regular_file(cfg.embeddings.api_key_file),
          "missing " + cfg.embeddings.api_key_file);
    for (const auto& r : cfg.repos) {
        check(fs::is_directory(r.path), "repo " + r.name + ": no directory " + r.path);
        if (r.kind == "git" && fs::is_directory(r.path)) {
            try {
                GitSource g(r.path, r.ref);
                check(!g.revision().empty(), "repo " + r.name + ": cannot resolve " + r.ref);
            } catch (const std::exception& e) {
                check(false, "repo " + r.name + ": " + e.what());
            }
        }
    }
    std::printf("%s: %zu repo(s), embeddings %s, %s\n", path.c_str(), cfg.repos.size(), cfg.embeddings.kind.c_str(),
                problems == 0 ? "ok" : "problems found");
    return problems == 0 ? 0 : 1;
}

int print_chunks(const std::string& file) {
    using namespace opca::context;
    Config cfg;
    const auto tok = make_tokenizer({});
    const Chunker chunker(cfg.chunking, *tok);
    const std::string content = [&] {
        std::FILE* f = std::fopen(file.c_str(), "rb");
        if (!f) throw std::runtime_error("cannot read " + file);
        std::string s;
        char buf[65536];
        size_t n;
        while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) s.append(buf, n);
        std::fclose(f);
        return s;
    }();
    for (const auto& c : chunker.chunk(file, content)) {
        std::printf("--- lines %d-%d  %s  %s  (~%d tokens)\n", c.start_line, c.end_line, c.kind.c_str(), c.symbol.c_str(), c.tokens);
    }
    return 0;
}

int run(const std::string& config_path) {
    using namespace opca;
    using namespace opca::context;

    sigset_t signals;
    sigemptyset(&signals);
    sigaddset(&signals, SIGINT);
    sigaddset(&signals, SIGTERM);
    pthread_sigmask(SIG_BLOCK, &signals, nullptr);
    std::signal(SIGPIPE, SIG_IGN);

    const Config cfg = load_config(config_path);
    log::set_level_from_string(cfg.log_level);
    log::set_json(cfg.log_json);
    OPCA_LOG_INFO("main", "opca-contextd %s starting with %s", kVersion, config_path.c_str());

    KeyStore keys;
    if (!cfg.server.api_key_file.empty()) keys = KeyStore::load(cfg.server.api_key_file);
    else OPCA_LOG_WARN("main", "no server.api_key_file: any process that reaches the port can query the index");

    metrics::Registry registry;
    const auto tokenizer = make_tokenizer(cfg.tokenizer.model_path);
    OPCA_LOG_INFO("main", "token counts: %s", tokenizer->exact() ? "model vocabulary" : "estimate (no tokenizer.model_path)");
    const Chunker chunker(cfg.chunking, *tokenizer);
    auto embedder = make_embedder(cfg);

    // The embedding model fixes the vector dimensions; wait for the service if it is still loading.
    std::string signature;
    int dims = 0;
    for (int attempt = 0;; ++attempt) {
        try {
            signature = embedder->signature();
            dims = embedder->dims();
            break;
        } catch (const std::exception& e) {
            if (attempt % 10 == 0) OPCA_LOG_WARN("main", "embedding service not ready (%s); retrying", e.what());
            timespec ts{2, 0};
            if (sigtimedwait(&signals, nullptr, &ts) > 0) return 0;
        }
    }
    Store store(cfg.index.dir, signature, dims);
    Indexer indexer(cfg, store, chunker, *embedder, registry);
    Retriever retriever(cfg, store, *embedder, *tokenizer, registry);
    Server server(cfg, retriever, indexer, store, registry, std::move(keys));
    const int port = server.bind();

    // Sandbox before any repository data is read or any thread starts: the embedding service is
    // the one TCP destination (its address was resolved above; no DNS once the filter is on), and
    // git runs as a child that inherits both layers.
    if (cfg.sandbox != sandbox::Mode::Off) {
        std::vector<uint16_t> ports;
        if (cfg.embeddings.kind == "service") ports.push_back(port_of(cfg.embeddings.url));
        const auto ll = sandbox::restrict_tcp_ports(ports, {});
        if (ll.installed) OPCA_LOG_INFO("main", "%s", ll.detail.c_str());
        else OPCA_LOG_WARN("main", "Landlock not applied (%s)", ll.detail.c_str());
        const auto sc = sandbox::install_network_filter(sandbox::NetPolicy::UnixAndTcp, cfg.sandbox == sandbox::Mode::Strict);
        if (sc.installed) {
            OPCA_LOG_INFO("main", "%s", sc.detail.c_str());
        } else if (cfg.sandbox == sandbox::Mode::BestEffort) {
            OPCA_LOG_WARN("main", "seccomp not installed (%s)", sc.detail.c_str());
        } else {
            OPCA_LOG_ERROR("main", "security.sandbox = %s but %s", sandbox::mode_name(cfg.sandbox), sc.detail.c_str());
            return 1;
        }
    }

    retriever.start();
    indexer.start();
    std::thread http([&] { server.serve(); });
    OPCA_LOG_INFO("main", "listening on %s:%d, %zu repo(s), embeddings %s (%d dims)", cfg.server.host.c_str(), port, cfg.repos.size(),
                  signature.c_str(), dims);

    int sig = 0;
    sigwait(&signals, &sig);
    OPCA_LOG_INFO("main", "signal %d: shutting down", sig);
    server.stop();
    http.join();
    indexer.stop();
    retriever.stop();
    store.save();
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc >= 2 && std::strcmp(argv[1], "--version") == 0) {
            std::printf("opca-contextd %s\n", kVersion);
            return 0;
        }
        if (argc == 3 && std::strcmp(argv[1], "--config") == 0) return run(argv[2]);
        if (argc == 3 && std::strcmp(argv[1], "--check-config") == 0) return check_config(argv[2]);
        if (argc == 3 && std::strcmp(argv[1], "--chunk") == 0) return print_chunks(argv[2]);
        usage();
        return 2;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "opca-contextd: %s\n", e.what());
        return 1;
    }
}
