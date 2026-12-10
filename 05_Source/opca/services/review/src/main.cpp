// opca-reviewd: secure code review (static analyzers + model triage) as JSON or SARIF.

#include "opca/common/keys.hpp"
#include "opca/common/log.hpp"
#include "opca/common/metrics.hpp"
#include "opca/common/sandbox.hpp"
#include "opca/review/config.hpp"
#include "opca/review/review.hpp"
#include "opca/review/server.hpp"

#include <nlohmann/json.hpp>

#include <csignal>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>

#include <pthread.h>
#include <unistd.h>

namespace {

constexpr const char* kVersion = OPCA_VERSION;

void usage() {
    std::fputs(
        "usage:\n"
        "  opca-reviewd --config <file.toml>                 run the service\n"
        "  opca-reviewd --check-config <file.toml>           validate a configuration and the analyzers it names\n"
        "  opca-reviewd --scan <file>... [--sarif] [--config <file.toml>]\n"
        "                                                    review local files once and print the report\n"
        "                                                    (CI, pre-commit); exit 1 if a high or critical finding\n"
        "  opca-reviewd --version\n",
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
    using namespace opca::review;
    const Config cfg = load_config(path);
    int problems = 0;
    namespace fs = std::filesystem;
    auto tool = [&](const std::string& p, const char* name) {
        if (p.empty()) {
            std::printf("%s: disabled\n", name);
        } else if (::access(p.c_str(), X_OK) != 0) {
            std::fprintf(stderr, "%s: %s is not executable (install it or set it to \"\")\n", name, p.c_str());
            ++problems;
        } else {
            std::printf("%s: %s\n", name, p.c_str());
        }
    };
    tool(cfg.analyzers.clang_tidy, "clang-tidy");
    tool(cfg.analyzers.cppcheck, "cppcheck");
    tool(cfg.analyzers.semgrep, "semgrep");
    tool(cfg.analyzers.git, "git (patch checks)");
    if (!cfg.analyzers.semgrep_rules.empty() && !fs::exists(cfg.analyzers.semgrep_rules)) {
        std::fprintf(stderr, "semgrep rules not found: %s\n", cfg.analyzers.semgrep_rules.c_str());
        ++problems;
    }
    std::printf("%s: model triage %s, %s\n", path.c_str(), cfg.llm.url.empty() ? "off" : cfg.llm.url.c_str(),
                problems == 0 ? "ok" : "problems found");
    return problems == 0 ? 0 : 1;
}

int scan(const std::vector<std::string>& files, bool sarif, const std::string& config_path) {
    using namespace opca::review;
    Config cfg = config_path.empty() ? Config{} : load_config(config_path);
    cfg.review.work_dir = std::filesystem::temp_directory_path() / "opca-review-cli";
    opca::log::set_level_from_string("warn");
    opca::metrics::Registry reg;
    Reviewer reviewer(cfg, reg);
    ReviewRequest req;
    for (const auto& f : files) {
        std::ifstream in(f, std::ios::binary);
        if (!in) throw std::runtime_error("cannot read " + f);
        std::stringstream ss;
        ss << in.rdbuf();
        std::string rel = std::filesystem::path(f).lexically_normal().generic_string();
        while (rel.rfind("../", 0) == 0) rel = rel.substr(3);
        if (!rel.empty() && rel[0] == '/') rel = rel.substr(1);
        req.files.push_back({rel, ss.str()});
    }
    const Report r = reviewer.run(req);
    std::printf("%s\n", (sarif ? to_sarif(r) : to_json(r)).dump(2).c_str());
    for (const auto& f : r.findings) {
        if (f.severity >= Severity::High) return 1;
    }
    return 0;
}

int run(const std::string& config_path) {
    using namespace opca;
    using namespace opca::review;

    sigset_t signals;
    sigemptyset(&signals);
    sigaddset(&signals, SIGINT);
    sigaddset(&signals, SIGTERM);
    pthread_sigmask(SIG_BLOCK, &signals, nullptr);
    std::signal(SIGPIPE, SIG_IGN);

    const Config cfg = load_config(config_path);
    log::set_level_from_string(cfg.log_level);
    log::set_json(cfg.log_json);
    OPCA_LOG_INFO("main", "opca-reviewd %s starting with %s", kVersion, config_path.c_str());

    KeyStore keys;
    if (!cfg.server.api_key_file.empty()) keys = KeyStore::load(cfg.server.api_key_file);
    else OPCA_LOG_WARN("main", "no server.api_key_file: any process that reaches the port can submit reviews");

    metrics::Registry registry;
    Reviewer reviewer(cfg, registry);
    Server server(cfg, reviewer, registry, std::move(keys));
    const int port = server.bind();

    // The service may only reach the model service; analyzers run under a stricter filter (no
    // sockets but Unix) applied in each child before exec.
    if (cfg.sandbox != sandbox::Mode::Off) {
        std::vector<uint16_t> ports;
        if (!cfg.llm.url.empty()) ports.push_back(port_of(cfg.llm.url));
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

    std::thread http([&] { server.serve(); });
    OPCA_LOG_INFO("main", "listening on %s:%d, model triage %s", cfg.server.host.c_str(), port, cfg.llm.url.empty() ? "off" : "on");
    int sig = 0;
    sigwait(&signals, &sig);
    OPCA_LOG_INFO("main", "signal %d: shutting down", sig);
    server.stop();
    http.join();
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc >= 2 && std::strcmp(argv[1], "--version") == 0) {
            std::printf("opca-reviewd %s\n", kVersion);
            return 0;
        }
        if (argc == 3 && std::strcmp(argv[1], "--config") == 0) return run(argv[2]);
        if (argc == 3 && std::strcmp(argv[1], "--check-config") == 0) return check_config(argv[2]);
        if (argc >= 3 && std::strcmp(argv[1], "--scan") == 0) {
            std::vector<std::string> files;
            bool sarif = false;
            std::string config;
            for (int i = 2; i < argc; ++i) {
                if (std::strcmp(argv[i], "--sarif") == 0) sarif = true;
                else if (std::strcmp(argv[i], "--config") == 0 && i + 1 < argc) config = argv[++i];
                else files.emplace_back(argv[i]);
            }
            if (files.empty()) {
                usage();
                return 2;
            }
            return scan(files, sarif, config);
        }
        usage();
        return 2;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "opca-reviewd: %s\n", e.what());
        return 2;
    }
}
