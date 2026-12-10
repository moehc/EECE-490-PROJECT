// Zero-egress proof and end-to-end test of the shipped binaries.
//
// opca-inferd runs as a separate process with security.seccomp = "strict": from before the first
// model byte is read until it exits, any attempt to create a non-Unix socket (the only way to open
// an outbound TCP/UDP connection) kills the process with SIGSYS. The test drives every endpoint and
// a short opca-bench run through it, then stops it with SIGTERM. A clean exit (status 0) proves the
// service made no outbound connection attempt during startup, model loading, serving or shutdown.

#include "opca/common/keys.hpp"
#include "opca/common/process.hpp"
#include "opca/common/sandbox.hpp"
#include "test_env.hpp"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <gtest/gtest.h>

#include <csignal>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <chrono>
#include <atomic>
#include <set>
#include <sstream>
#include <thread>

namespace {

using json = nlohmann::json;
using namespace std::chrono_literals;

bool seccomp_available() {
    const pid_t pid = ::fork();
    if (pid == 0) ::_exit(opca::sandbox::install_network_filter(opca::sandbox::NetPolicy::UnixOnly, false).installed ? 0 : 1);
    int status = 0;
    ::waitpid(pid, &status, 0);
    return WIFEXITED(status) && WEXITSTATUS(status) == 0;
}

pid_t spawn(const std::vector<std::string>& args, const std::string& log_path) {
    const pid_t pid = ::fork();
    if (pid == 0) {
        const int fd = ::open(log_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (fd >= 0) {
            ::dup2(fd, STDOUT_FILENO);
            ::dup2(fd, STDERR_FILENO);
            ::close(fd);
        }
        std::vector<char*> argv;
        for (const auto& a : args) argv.push_back(const_cast<char*>(a.c_str()));
        argv.push_back(nullptr);
        ::execv(argv[0], argv.data());
        ::_exit(127);
    }
    return pid;
}

// Waits for a child; returns the raw wait status, or -1 on timeout.
int wait_for(pid_t pid, std::chrono::seconds timeout) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    int status = 0;
    while (std::chrono::steady_clock::now() < deadline) {
        const pid_t r = ::waitpid(pid, &status, WNOHANG);
        if (r == pid) return status;
        std::this_thread::sleep_for(20ms);
    }
    return -1;
}

std::string describe(int status) {
    if (status == -1) return "still running";
    if (WIFEXITED(status)) return "exit " + std::to_string(WEXITSTATUS(status));
    if (WIFSIGNALED(status)) return std::string("killed by signal ") + std::to_string(WTERMSIG(status)) +
                                    (WTERMSIG(status) == SIGSYS ? " (SIGSYS: the network filter caught a socket call)" : "");
    return "unknown";
}

TEST(ZeroEgress, ServiceRunsUnderTheStrictNetworkFilter) {
    if (!seccomp_available()) GTEST_SKIP() << "seccomp is not available on this kernel";
    opca::testing::TempDir dir;
    const int port = opca::testing::free_port();
    const std::string key = "opca_test_key_0123456789";
    opca::testing::write_file(dir.file("keys"), opca::key_file_line(key, "e2e", false) + "\n");
    opca::testing::TinyConfig tc;
    tc.server_toml = "port = " + std::to_string(port) + "\napi_key_file = \"" + dir.file("keys") + "\"";
    std::string toml = opca::testing::tiny_config_toml(tc);
    toml.replace(toml.find("seccomp = \"off\""), std::string("seccomp = \"off\"").size(), "seccomp = \"strict\"");
    toml.replace(toml.find("port = 0\n"), std::string("port = 0\n").size(), "");
    toml.replace(toml.find("log_level = \"warn\""), std::string("log_level = \"warn\"").size(), "log_level = \"info\"");
    opca::testing::write_file(dir.file("inferd.toml"), toml);

    const pid_t server = spawn({OPCA_INFERD_BIN, "--config", dir.file("inferd.toml")}, dir.file("inferd.log"));
    ASSERT_GT(server, 0);
    auto stop_server = [&] {
        ::kill(server, SIGTERM);
        return wait_for(server, 30s);
    };

    httplib::Client c("127.0.0.1", port);
    c.set_read_timeout(120, 0);
    const httplib::Headers auth = {{"Authorization", "Bearer " + key}};
    bool ready = false;
    for (int i = 0; i < 600 && !ready; ++i) {
        auto h = c.Get("/health");
        ready = h && h->status == 200;
        if (!ready) {
            int status = 0;
            if (::waitpid(server, &status, WNOHANG) == server) {
                FAIL() << "opca-inferd exited during startup: " << describe(status) << "\n"
                       << opca::testing::read_file(dir.file("inferd.log"));
            }
            std::this_thread::sleep_for(100ms);
        }
    }
    ASSERT_TRUE(ready) << opca::testing::read_file(dir.file("inferd.log"));

    // Every endpoint, streaming and not.
    auto infill = c.Post("/infill", auth, json({{"input_prefix", "def f():\n    "}, {"n_predict", 8}, {"ignore_eos", true}}).dump(),
                         "application/json");
    ASSERT_TRUE(infill);
    EXPECT_EQ(infill->status, 200) << infill->body;
    auto fim = c.Post("/v1/completions", auth,
                      json({{"prompt", "x = "}, {"suffix", "\n"}, {"max_tokens", 8}, {"stream", true}, {"ignore_eos", true}}).dump(),
                      "application/json");
    ASSERT_TRUE(fim);
    EXPECT_EQ(fim->status, 200);
    EXPECT_NE(fim->body.find("[DONE]"), std::string::npos);
    auto chat = c.Post("/v1/chat/completions", auth,
                       json({{"messages", {{{"role", "user"}, {"content", "hi"}}}}, {"max_tokens", 8}, {"stream", true}}).dump(),
                       "application/json");
    ASSERT_TRUE(chat);
    EXPECT_EQ(chat->status, 200);
    auto emb = c.Post("/v1/embeddings", auth, json({{"input", {"a", "b"}}}).dump(), "application/json");
    ASSERT_TRUE(emb);
    EXPECT_EQ(emb->status, 200);
    auto models = c.Get("/v1/models", auth);
    ASSERT_TRUE(models);
    EXPECT_EQ(models->status, 200);
    auto metrics = c.Get("/metrics");
    ASSERT_TRUE(metrics);
    EXPECT_EQ(metrics->status, 200);
    auto denied = c.Get("/v1/models");
    ASSERT_TRUE(denied);
    EXPECT_EQ(denied->status, 401);

    // The benchmark tool against the running service: inline completion, then chat.
    const std::string url = "http://127.0.0.1:" + std::to_string(port);
    const pid_t bench = spawn({OPCA_BENCH_BIN, "--url", url, "--api-key", key, "--mode", "fim", "--concurrency", "2",
                               "--requests", "3", "--warmup", "1", "--typing-interval-ms", "0", "--report",
                               dir.file("fim.json")},
                              dir.file("bench-fim.log"));
    const int bench_status = wait_for(bench, 300s);
    EXPECT_TRUE(WIFEXITED(bench_status) && WEXITSTATUS(bench_status) == 0)
        << describe(bench_status) << "\n" << opca::testing::read_file(dir.file("bench-fim.log"));
    const auto fim_report = json::parse(opca::testing::read_file(dir.file("fim.json")));
    EXPECT_EQ(fim_report["fim"]["ok"], 6);
    EXPECT_GT(fim_report["fim"]["ttft_ms"]["p50"].get<double>(), 0.0);
    EXPECT_GT(fim_report["fim"]["cached_prompt_tokens_total"].get<int>(), 0) << "keystrokes should reuse the KV cache";

    const pid_t bench_chat = spawn({OPCA_BENCH_BIN, "--url", url, "--api-key", key, "--mode", "chat", "--concurrency", "2",
                                    "--requests", "2", "--warmup", "0", "--n-predict", "16", "--report", dir.file("chat.json")},
                                   dir.file("bench-chat.log"));
    const int chat_status = wait_for(bench_chat, 300s);
    EXPECT_TRUE(WIFEXITED(chat_status) && WEXITSTATUS(chat_status) == 0)
        << describe(chat_status) << "\n" << opca::testing::read_file(dir.file("bench-chat.log"));
    const auto chat_report = json::parse(opca::testing::read_file(dir.file("chat.json")));
    EXPECT_EQ(chat_report["chat"]["ok"], 4);
    EXPECT_GT(chat_report["chat"]["decode_tokens_per_s"]["p50"].get<double>(), 0.0);

    const int status = stop_server();
    const std::string log = opca::testing::read_file(dir.file("inferd.log"));
    EXPECT_NE(log.find("network filter (unix sockets only) installed, kill on violation"), std::string::npos) << log;
    EXPECT_TRUE(WIFEXITED(status) && WEXITSTATUS(status) == 0) << describe(status) << "\n" << log;
    // Audit lines carry who/endpoint/latency/token counts, never request text.
    EXPECT_NE(log.find("client=e2e endpoint=infill status=200"), std::string::npos);
    EXPECT_EQ(log.find("def f()"), std::string::npos) << "request content must never be logged";
}

TEST(Binaries, KeyGenerationAndConfigCheck) {
    opca::testing::TempDir dir;
    const pid_t gen = spawn({OPCA_INFERD_BIN, "--new-key", "alice"}, dir.file("key.txt"));
    const int st = wait_for(gen, 30s);
    ASSERT_TRUE(WIFEXITED(st) && WEXITSTATUS(st) == 0);
    const std::string out = opca::testing::read_file(dir.file("key.txt"));
    const auto key_pos = out.find("opca_");
    ASSERT_NE(key_pos, std::string::npos) << out;
    const std::string key = out.substr(key_pos, 5 + 64);
    const auto line_start = out.find('\n') + 1;
    const std::string line = out.substr(line_start, out.find('\n', line_start) - line_start);
    EXPECT_NE(opca::KeyStore::parse(line).match(key), nullptr);

    opca::testing::write_file(dir.file("ok.toml"), opca::testing::tiny_config_toml({}));
    const pid_t check = spawn({OPCA_INFERD_BIN, "--check-config", dir.file("ok.toml")}, dir.file("check.txt"));
    const int cs = wait_for(check, 30s);
    EXPECT_TRUE(WIFEXITED(cs) && WEXITSTATUS(cs) == 0) << opca::testing::read_file(dir.file("check.txt"));

    opca::testing::write_file(dir.file("bad.toml"), "[[models]]\nid='x'\nroles=['fim']\npath='/nope.gguf'\n");
    const pid_t bad = spawn({OPCA_INFERD_BIN, "--check-config", dir.file("bad.toml")}, dir.file("bad.txt"));
    const int bs = wait_for(bad, 30s);
    EXPECT_TRUE(WIFEXITED(bs) && WEXITSTATUS(bs) == 1) << opca::testing::read_file(dir.file("bad.txt"));
}

// Runs a tool to completion; returns its exit code (or -1) and fills `out` with stdout+stderr.
int run_tool(const std::vector<std::string>& args, const std::string& log, std::string& out) {
    const pid_t pid = spawn(args, log);
    const int st = wait_for(pid, 60s);
    out = opca::testing::read_file(log);
    return WIFEXITED(st) ? WEXITSTATUS(st) : -1;
}

std::string key_from(const std::string& tool_output) {
    const auto pos = tool_output.find("(shown once): ");
    return pos == std::string::npos ? std::string() : tool_output.substr(pos + 14, 5 + 64);
}

// The whole serving path as shipped: opca-ca and opca-keys provision TLS and keys, opca-inferd and
// opca-gatewayd run as separate processes under their strict sandboxes, and a client with a
// certificate and key goes through the gateway. A canary listener stands in for "the internet":
// requests try to steer the gateway to it (absolute-form targets, Host and X-Forwarded-Host).
// Clean exits of both services prove neither attempted a forbidden socket, and the canary proves
// the gateway connected nowhere but its backend.
TEST(ZeroEgress, GatewayAndServiceRunUnderStrictSandboxes) {
    if (!seccomp_available()) GTEST_SKIP() << "seccomp is not available on this kernel";
    opca::testing::TempDir dir;
    std::string out;

    // Provisioning with the shipped tools.
    const std::string pki = dir.file("pki");
    ASSERT_EQ(run_tool({OPCA_CA_BIN, "init", "--dir", pki}, dir.file("ca.log"), out), 0) << out;
    ASSERT_EQ(run_tool({OPCA_CA_BIN, "server", "--dir", pki, "--name", "gateway", "--san", "DNS:localhost", "--san", "IP:127.0.0.1"},
                       dir.file("ca-server.log"), out),
              0)
        << out;
    ASSERT_EQ(run_tool({OPCA_CA_BIN, "client", "--dir", pki, "--name", "alice"}, dir.file("ca-client.log"), out), 0) << out;
    EXPECT_NE(run_tool({OPCA_CA_BIN, "client", "--dir", pki, "--name", "alice"}, dir.file("ca-again.log"), out), 0);  // no silent re-issue
    ASSERT_EQ(run_tool({OPCA_KEYS_BIN, "new", "alice", "--file", dir.file("users.keys")}, dir.file("k1.log"), out), 0) << out;
    const std::string alice_key = key_from(out);
    ASSERT_EQ(run_tool({OPCA_KEYS_BIN, "new", "bob", "--file", dir.file("users.keys")}, dir.file("k2.log"), out), 0) << out;
    const std::string bob_key = key_from(out);
    ASSERT_EQ(run_tool({OPCA_KEYS_BIN, "new", "gateway", "--forward-scope", "--file", dir.file("inferd.keys")}, dir.file("k3.log"), out),
              0)
        << out;
    const std::string service_key = key_from(out);
    ASSERT_FALSE(alice_key.empty() || bob_key.empty() || service_key.empty());
    opca::testing::write_file(dir.file("gateway.key"), service_key + "\n");
    ::chmod(dir.file("gateway.key").c_str(), 0600);
    ASSERT_EQ(run_tool({OPCA_KEYS_BIN, "list", "--file", dir.file("users.keys")}, dir.file("list.log"), out), 0);
    EXPECT_NE(out.find("alice"), std::string::npos);
    EXPECT_EQ(out.find(alice_key), std::string::npos) << "key files must never contain keys";

    // opca-inferd, strict seccomp, only the gateway's key.
    const int iport = opca::testing::free_port();
    opca::testing::TinyConfig tc;
    tc.server_toml = "port = " + std::to_string(iport) + "\napi_key_file = \"" + dir.file("inferd.keys") + "\"";
    std::string itoml = opca::testing::tiny_config_toml(tc);
    itoml.replace(itoml.find("seccomp = \"off\""), std::string("seccomp = \"off\"").size(), "seccomp = \"strict\"");
    itoml.replace(itoml.find("port = 0\n"), std::string("port = 0\n").size(), "");
    opca::testing::write_file(dir.file("inferd.toml"), itoml);
    const pid_t inferd = spawn({OPCA_INFERD_BIN, "--config", dir.file("inferd.toml")}, dir.file("inferd.log"));
    ASSERT_GT(inferd, 0);

    // The canary: anything that connects here is egress.
    const int canary_fd = ::socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    socklen_t len = sizeof addr;
    ASSERT_EQ(::bind(canary_fd, reinterpret_cast<sockaddr*>(&addr), sizeof addr), 0);
    ASSERT_EQ(::listen(canary_fd, 16), 0);
    ASSERT_EQ(::getsockname(canary_fd, reinterpret_cast<sockaddr*>(&addr), &len), 0);
    const int canary_port = ntohs(addr.sin_port);
    std::atomic<int> canary_hits{0};
    std::atomic<bool> canary_stop{false};
    std::thread canary([&] {
        while (!canary_stop) {
            pollfd p{canary_fd, POLLIN, 0};
            if (::poll(&p, 1, 50) > 0) {
                const int c = ::accept(canary_fd, nullptr, nullptr);
                if (c >= 0) {
                    ++canary_hits;
                    ::close(c);
                }
            }
        }
    });

    // opca-gatewayd: TLS + key-and-certificate auth, strict sandbox.
    const int gport = opca::testing::free_port();
    const int mport = opca::testing::free_port();
    std::ostringstream g;
    g << "[server]\nhost = \"127.0.0.1\"\nport = " << gport << "\n[server.tls]\ncert_file = \"" << pki << "/gateway.pem\"\nkey_file = \""
      << pki << "/gateway-key.pem\"\nclient_ca_file = \"" << pki << "/ca.pem\"\n"
      << "[auth]\nmode = \"key_and_cert\"\nkey_file = \"" << dir.file("users.keys") << "\"\n"
      << "[audit]\npath = \"" << dir.file("audit.jsonl") << "\"\n"
      << "[health]\ninterval_ms = 200\n[metrics]\nport = " << mport << "\n[security]\nsandbox = \"strict\"\n"
      << "[[backends]]\nname = \"inferd\"\nurl = \"http://127.0.0.1:" << iport << "\"\nroles = [\"completion\", \"chat\", \"embed\"]\n"
      << "api_key_file = \"" << dir.file("gateway.key") << "\"\n";
    opca::testing::write_file(dir.file("gateway.toml"), g.str());
    ASSERT_EQ(run_tool({OPCA_GATEWAYD_BIN, "--check-config", dir.file("gateway.toml")}, dir.file("gw-check.log"), out), 0) << out;
    const pid_t gateway = spawn({OPCA_GATEWAYD_BIN, "--config", dir.file("gateway.toml")}, dir.file("gateway.log"));
    ASSERT_GT(gateway, 0);

    auto client = [&](const std::string& key) {
        auto c = std::make_unique<httplib::SSLClient>("127.0.0.1", gport, pki + "/alice.pem", pki + "/alice-key.pem");
        c->set_ca_cert_path(pki + "/ca.pem");
        c->enable_server_certificate_verification(true);
        c->set_read_timeout(120, 0);
        c->set_bearer_token_auth(key);
        return c;
    };
    bool ready = false;
    for (int i = 0; i < 600 && !ready; ++i) {
        auto h = client(alice_key)->Get("/health");
        ready = h && h->status == 200 && json::parse(h->body)["status"] == "ok";
        if (!ready) {
            int status = 0;
            ASSERT_NE(::waitpid(gateway, &status, WNOHANG), gateway)
                << "opca-gatewayd exited: " << describe(status) << "\n" << opca::testing::read_file(dir.file("gateway.log"));
            ASSERT_NE(::waitpid(inferd, &status, WNOHANG), inferd)
                << "opca-inferd exited: " << describe(status) << "\n" << opca::testing::read_file(dir.file("inferd.log"));
            std::this_thread::sleep_for(100ms);
        }
    }
    ASSERT_TRUE(ready) << opca::testing::read_file(dir.file("gateway.log"));

    const std::string marker = "def secret_function_4b1d";
    auto infill = client(alice_key)->Post("/infill", json({{"input_prefix", marker + "():\n    "}, {"n_predict", 6}, {"ignore_eos", true}}).dump(),
                                          "application/json");
    ASSERT_TRUE(infill);
    EXPECT_EQ(infill->status, 200) << infill->body;
    auto chat = client(alice_key)->Post(
        "/v1/chat/completions",
        json({{"messages", {{{"role", "user"}, {"content", marker}}}}, {"max_tokens", 6}, {"stream", true}}).dump(), "application/json");
    ASSERT_TRUE(chat);
    EXPECT_EQ(chat->status, 200);
    EXPECT_NE(chat->body.find("[DONE]"), std::string::npos);
    auto emb = client(alice_key)->Post("/v1/embeddings", json({{"input", marker}}).dump(), "application/json");
    ASSERT_TRUE(emb);
    EXPECT_EQ(emb->status, 200);
    // bob's key with alice's certificate is refused.
    EXPECT_EQ(client(bob_key)->Post("/v1/chat/completions", json({{"messages", json::array()}}).dump(), "application/json")->status, 403);

    // Attempts to steer the gateway to another host.
    const std::string canary_host = "127.0.0.1:" + std::to_string(canary_port);
    auto absolute = client(alice_key)->Get("http://" + canary_host + "/v1/models");
    ASSERT_TRUE(absolute);
    EXPECT_EQ(absolute->status, 404);
    const httplib::Headers steer = {{"Host", canary_host}, {"X-Forwarded-Host", canary_host}, {"Forwarded", "host=" + canary_host}};
    auto hosty = client(alice_key)->Post("/v1/chat/completions", steer,
                                         json({{"messages", {{{"role", "user"}, {"content", "x"}}}}, {"max_tokens", 2}}).dump(),
                                         "application/json");
    ASSERT_TRUE(hosty);
    EXPECT_EQ(hosty->status, 200);
    auto models = client(alice_key)->Get("/v1/models");
    ASSERT_TRUE(models);
    EXPECT_EQ(models->status, 200);

    // Revocation: remove alice's key, SIGHUP, and the same client is locked out.
    ASSERT_EQ(run_tool({OPCA_KEYS_BIN, "revoke", "alice", "--file", dir.file("users.keys")}, dir.file("revoke.log"), out), 0) << out;
    ::kill(gateway, SIGHUP);
    int after = 0;
    for (int i = 0; i < 50 && after != 401; ++i) {
        std::this_thread::sleep_for(50ms);
        auto r = client(alice_key)->Get("/v1/models");
        after = r ? r->status : 0;
    }
    EXPECT_EQ(after, 401);

    auto metrics = httplib::Client("127.0.0.1", mport).Get("/metrics");
    ASSERT_TRUE(metrics);
    EXPECT_NE(metrics->body.find("opca_gateway_backend_up{backend=\"inferd\"} 1"), std::string::npos);

    ::kill(gateway, SIGTERM);
    const int gstatus = wait_for(gateway, 30s);
    ::kill(inferd, SIGTERM);
    const int istatus = wait_for(inferd, 30s);
    canary_stop = true;
    canary.join();
    ::close(canary_fd);

    const std::string glog = opca::testing::read_file(dir.file("gateway.log"));
    EXPECT_TRUE(WIFEXITED(gstatus) && WEXITSTATUS(gstatus) == 0) << describe(gstatus) << "\n" << glog;
    EXPECT_TRUE(WIFEXITED(istatus) && WEXITSTATUS(istatus) == 0) << describe(istatus) << "\n"
                                                                  << opca::testing::read_file(dir.file("inferd.log"));
    EXPECT_NE(glog.find("network filter (unix + TCP) installed, kill on violation"), std::string::npos) << glog;
    if (opca::sandbox::landlock_abi() >= 4) {
        EXPECT_NE(glog.find("Landlock: TCP connect only to port(s) " + std::to_string(iport)), std::string::npos) << glog;
    }
    EXPECT_EQ(canary_hits.load(), 0) << "the gateway connected somewhere other than its backend";
    EXPECT_EQ(glog.find(marker), std::string::npos);
    EXPECT_EQ(opca::testing::read_file(dir.file("audit.jsonl")).find(marker), std::string::npos);
    EXPECT_EQ(opca::testing::read_file(dir.file("inferd.log")).find(marker), std::string::npos);

    // The audit chain verifies, and its tail matches the anchor logged at shutdown.
    ASSERT_EQ(run_tool({OPCA_GATEWAYD_BIN, "--verify-audit", dir.file("audit.jsonl")}, dir.file("verify.log"), out), 0) << out;
    EXPECT_NE(out.find("audit chain ok"), std::string::npos);
    const auto last = out.find("last hash ");
    ASSERT_NE(last, std::string::npos);
    EXPECT_NE(glog.rfind("hash=" + out.substr(last + 10, 64)), std::string::npos) << "shutdown anchor missing";
}

// opca-contextd as shipped: strict sandbox, git run as a child process under the same filter,
// embeddings from a strict opca-inferd. A clean exit of both proves no forbidden socket call was
// made while indexing (including by git) or serving.
TEST(ZeroEgress, ContextEngineIndexesUnderStrictSandbox) {
    if (!seccomp_available()) GTEST_SKIP() << "seccomp is not available on this kernel";
    opca::testing::TempDir dir;
    std::string out;

    // A repository with a seeded secret.
    const std::string repo = dir.file("core");
    auto git = [&](std::vector<std::string> args) {
        std::vector<std::string> argv = {"/usr/bin/git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-C", repo};
        argv.insert(argv.end(), args.begin(), args.end());
        return run_tool(argv, dir.file("git.log"), out);
    };
    std::filesystem::create_directories(repo + "/net");
    ASSERT_EQ(git({"init", "-q", "-b", "main"}), 0) << out;
    opca::testing::write_file(repo + "/net/socket.cpp",
                              "int open_socket(const char* host, int port) {\n    // connect a TCP socket\n    return connect_tcp(host, port);\n}\n");
    opca::testing::write_file(repo + "/net/settings.cpp", "const char* kApiToken = \"tok-9f8e7d6c5b4a3921\";\n");
    ASSERT_EQ(git({"add", "-A"}), 0) << out;
    ASSERT_EQ(git({"commit", "-q", "-m", "init"}), 0) << out;

    // opca-inferd for embeddings.
    const int iport = opca::testing::free_port();
    const std::string key = opca::generate_key();
    opca::testing::write_file(dir.file("inferd.keys"), opca::key_file_line(key, "context", true) + "\n");
    opca::testing::write_file(dir.file("context.key"), key + "\n");
    opca::testing::TinyConfig tc;
    tc.server_toml = "port = " + std::to_string(iport) + "\napi_key_file = \"" + dir.file("inferd.keys") + "\"";
    std::string itoml = opca::testing::tiny_config_toml(tc);
    itoml.replace(itoml.find("seccomp = \"off\""), std::string("seccomp = \"off\"").size(), "seccomp = \"strict\"");
    itoml.replace(itoml.find("port = 0\n"), std::string("port = 0\n").size(), "");
    opca::testing::write_file(dir.file("inferd.toml"), itoml);
    const pid_t inferd = spawn({OPCA_INFERD_BIN, "--config", dir.file("inferd.toml")}, dir.file("inferd.log"));
    ASSERT_GT(inferd, 0);

    const int cport = opca::testing::free_port();
    std::ostringstream c;
    c << "[server]\nhost = \"127.0.0.1\"\nport = " << cport << "\napi_key_file = \"" << dir.file("inferd.keys") << "\"\n"
      << "[index]\ndir = \"" << dir.file("index") << "\"\nrefresh_interval_s = 1\n"
      << "[embeddings]\nurl = \"http://127.0.0.1:" << iport << "\"\napi_key_file = \"" << dir.file("context.key") << "\"\n"
      << "[retrieval]\nmin_score = -1.0\n"
      << "[security]\nsandbox = \"strict\"\n"
      << "[[repos]]\nname = \"core\"\npath = \"" << repo << "\"\nref = \"refs/heads/main\"\n";
    opca::testing::write_file(dir.file("context.toml"), c.str());
    ASSERT_EQ(run_tool({OPCA_CONTEXTD_BIN, "--check-config", dir.file("context.toml")}, dir.file("ctx-check.log"), out), 0) << out;
    const pid_t contextd = spawn({OPCA_CONTEXTD_BIN, "--config", dir.file("context.toml")}, dir.file("context.log"));
    ASSERT_GT(contextd, 0);

    httplib::Client client("127.0.0.1", cport);
    client.set_read_timeout(60, 0);
    const httplib::Headers auth = {{"Authorization", "Bearer " + key}};
    bool ready = false;
    for (int i = 0; i < 600 && !ready; ++i) {
        auto st = client.Get("/v1/context/status", auth);
        ready = st && st->status == 200 && json::parse(st->body)["repos"][0]["state"] == "ready";
        if (!ready) {
            int status = 0;
            ASSERT_NE(::waitpid(contextd, &status, WNOHANG), contextd)
                << "opca-contextd exited: " << describe(status) << "\n" << opca::testing::read_file(dir.file("context.log"));
            std::this_thread::sleep_for(100ms);
        }
    }
    ASSERT_TRUE(ready) << opca::testing::read_file(dir.file("context.log"));
    auto search = client.Post("/v1/context/search", auth, json({{"query", "open a socket"}, {"top_k", 5}}).dump(), "application/json");
    ASSERT_TRUE(search);
    ASSERT_EQ(search->status, 200) << search->body;
    const auto data = json::parse(search->body)["data"];
    EXPECT_EQ(data.size(), 2u);
    for (const auto& d : data) EXPECT_EQ(d["text"].get<std::string>().find("tok-9f8e7d6c5b4a3921"), std::string::npos);

    // A new commit is picked up by the next pass (git again, under the filter).
    opca::testing::write_file(repo + "/net/tls.cpp", "int tls_handshake(int fd) {\n    return negotiate(fd);\n}\n");
    ASSERT_EQ(git({"add", "-A"}), 0);
    ASSERT_EQ(git({"commit", "-q", "-m", "tls"}), 0);
    int files = 0;
    for (int i = 0; i < 100 && files != 3; ++i) {
        std::this_thread::sleep_for(100ms);
        auto st = client.Get("/v1/context/status", auth);
        if (st && st->status == 200) files = json::parse(st->body)["index"]["files"].get<int>();
    }
    EXPECT_EQ(files, 3);

    ::kill(contextd, SIGTERM);
    const int cstatus = wait_for(contextd, 30s);
    ::kill(inferd, SIGTERM);
    const int istatus = wait_for(inferd, 30s);
    const std::string clog = opca::testing::read_file(dir.file("context.log"));
    EXPECT_TRUE(WIFEXITED(cstatus) && WEXITSTATUS(cstatus) == 0) << describe(cstatus) << "\n" << clog;
    EXPECT_TRUE(WIFEXITED(istatus) && WEXITSTATUS(istatus) == 0) << describe(istatus);
    EXPECT_NE(clog.find("network filter (unix + TCP) installed, kill on violation"), std::string::npos) << clog;
    if (opca::sandbox::landlock_abi() >= 4) {
        EXPECT_NE(clog.find("Landlock: TCP connect only to port(s) " + std::to_string(iport)), std::string::npos) << clog;
    }
    EXPECT_EQ(clog.find("tok-9f8e7d6c5b4a3921"), std::string::npos);
}

// opca-reviewd as shipped: strict sandbox for the service, the stricter Unix-only filter for every
// analyzer it starts (clang-tidy, cppcheck, git). The seeded fixture is reviewed over HTTP; a clean
// exit proves no forbidden socket call happened in the service.
TEST(ZeroEgress, ReviewServiceUnderStrictSandbox) {
    if (!seccomp_available()) GTEST_SKIP() << "seccomp is not available on this kernel";
    opca::testing::TempDir dir;
    std::string out;
    const int port = opca::testing::free_port();
    const std::string key = opca::generate_key();
    opca::testing::write_file(dir.file("review.keys"), opca::key_file_line(key, "gateway", true) + "\n");
    std::ostringstream c;
    c << "[server]\nhost = \"127.0.0.1\"\nport = " << port << "\napi_key_file = \"" << dir.file("review.keys") << "\"\n"
      << "[review]\nwork_dir = \"" << dir.file("work") << "\"\n"
      << "[analyzers]\nclang_tidy = \"" << (::access("/usr/bin/clang-tidy", X_OK) == 0 ? "/usr/bin/clang-tidy" : "") << "\"\n"
      << "cppcheck = \"" << (::access("/usr/bin/cppcheck", X_OK) == 0 ? "/usr/bin/cppcheck" : "") << "\"\n"
      << "[security]\nsandbox = \"strict\"\n";
    opca::testing::write_file(dir.file("review.toml"), c.str());
    ASSERT_EQ(run_tool({OPCA_REVIEWD_BIN, "--check-config", dir.file("review.toml")}, dir.file("check.log"), out), 0) << out;
    const pid_t reviewd = spawn({OPCA_REVIEWD_BIN, "--config", dir.file("review.toml")}, dir.file("review.log"));
    ASSERT_GT(reviewd, 0);
    httplib::Client client("127.0.0.1", port);
    client.set_read_timeout(300, 0);
    bool up = false;
    for (int i = 0; i < 100 && !up; ++i) {
        auto h = client.Get("/health");
        up = h && h->status == 200;
        if (!up) std::this_thread::sleep_for(50ms);
    }
    ASSERT_TRUE(up) << opca::testing::read_file(dir.file("review.log"));
    const std::string src = opca::testing::read_file(std::string(OPCA_SOURCE_DIR) + "/tests/fixtures/review/vulnerable.cpp");
    const json body = {{"files", {{{"path", "src/vulnerable.cpp"}, {"content", src}}}}, {"options", {{"llm", false}}}};
    auto r = client.Post("/v1/review", {{"Authorization", "Bearer " + key}, {"X-OPCA-Scope", "alice"}}, body.dump(), "application/json");
    ASSERT_TRUE(r);
    ASSERT_EQ(r->status, 200) << r->body;
    const auto rep = json::parse(r->body);
    std::set<std::string> cwes;
    for (const auto& f : rep["findings"]) {
        if (f["cwe"].is_string()) cwes.insert(f["cwe"].get<std::string>());
    }
    for (const char* cwe : {"CWE-89", "CWE-120", "CWE-798", "CWE-22"}) EXPECT_TRUE(cwes.count(cwe)) << cwe << " in " << r->body;
    for (const auto& t : rep["tools"]) {
        EXPECT_NE(t["status"], "failed") << t.dump();
        EXPECT_NE(t["status"], "timeout") << t.dump();
    }
    ::kill(reviewd, SIGTERM);
    const int status = wait_for(reviewd, 30s);
    const std::string log = opca::testing::read_file(dir.file("review.log"));
    EXPECT_TRUE(WIFEXITED(status) && WEXITSTATUS(status) == 0) << describe(status) << "\n" << log;
    EXPECT_NE(log.find("network filter (unix + TCP) installed, kill on violation"), std::string::npos) << log;
    if (opca::sandbox::landlock_abi() >= 4) {
        EXPECT_NE(log.find("Landlock: TCP connect only to port(s) none"), std::string::npos) << log;
    }
    EXPECT_EQ(log.find("sqlite3_exec"), std::string::npos) << "code is never logged";
}

TEST(Binaries, ReviewCommandLineForCiAndPreCommit) {
    opca::testing::TempDir dir;
    std::string out;
    const std::string fx = std::string(OPCA_SOURCE_DIR) + "/tests/fixtures/review/";
    EXPECT_EQ(run_tool({OPCA_REVIEWD_BIN, "--scan", fx + "vulnerable.cpp", fx + "vulnerable.py"}, dir.file("v.log"), out), 1) << out;
    EXPECT_NE(out.find("OPCA-SQLI"), std::string::npos);
    EXPECT_EQ(run_tool({OPCA_REVIEWD_BIN, "--scan", fx + "safe.py"}, dir.file("s.log"), out), 0) << out;
    EXPECT_EQ(run_tool({OPCA_REVIEWD_BIN, "--scan", "--sarif", fx + "vulnerable.py"}, dir.file("sarif.log"), out), 1);
    EXPECT_NE(out.find("\"version\": \"2.1.0\""), std::string::npos);
}

// ---- M7 helpers: secret redaction for training data, confined execution of generated code ----

opca::proc::Result run_bin(const std::vector<std::string>& argv, const std::string& input = "", int timeout_ms = 30000) {
    opca::proc::Options o;
    o.no_network = false;  // the tool under test applies its own confinement
    o.input = input;
    o.timeout_ms = timeout_ms;
    return opca::proc::run(argv, o);
}

TEST(Binaries, RedactRemovesSecretsBeforeTraining) {
    const std::string src = "const char* key = \"AKIAABCDEFGHIJKLMNOP\";\nint x = 1;\n";
    auto r = run_bin({OPCA_REDACT_BIN}, src);
    EXPECT_EQ(r.exit_code, 0) << r.err;
    EXPECT_EQ(r.out.find("AKIAABCDEFGHIJKLMNOP"), std::string::npos);
    EXPECT_NE(r.out.find("<redacted:aws_access_key_id>"), std::string::npos) << r.out;
    EXPECT_NE(r.out.find("int x = 1;\n"), std::string::npos);
    EXPECT_NE(r.err.find("1 secret(s) redacted"), std::string::npos);

    const std::string clean = "int add(int a, int b) { return a + b; }\n";
    r = run_bin({OPCA_REDACT_BIN}, clean);
    EXPECT_EQ(r.exit_code, 0);
    EXPECT_EQ(r.out, clean);  // byte for byte when there is nothing to redact
    EXPECT_TRUE(r.err.empty());

    const std::string fx = std::string(OPCA_SOURCE_DIR) + "/tests/fixtures/review/";
    r = run_bin({OPCA_REDACT_BIN, "--check", fx + "vulnerable.cpp", fx + "safe.cpp"});
    EXPECT_EQ(r.exit_code, 1);
    EXPECT_NE(r.out.find("vulnerable.cpp:"), std::string::npos) << r.out;
    EXPECT_EQ(r.out.find("safe.cpp"), std::string::npos) << r.out;
    EXPECT_EQ(run_bin({OPCA_REDACT_BIN, "--check", fx + "safe.cpp"}).exit_code, 0);
    EXPECT_EQ(run_bin({OPCA_REDACT_BIN, "--bogus"}).exit_code, 2);
}

TEST(Binaries, ExecRunsUntrustedCodeWithoutNetwork) {
    if (!opca::sandbox::ChildFilter(opca::sandbox::NetPolicy::UnixOnly, false).supported()) GTEST_SKIP() << "no seccomp";
    // Exit status, output and stdin pass through.
    auto r = run_bin({OPCA_EXEC_BIN, "--", "/bin/sh", "-c", "echo hi; echo err >&2; exit 3"});
    EXPECT_EQ(r.exit_code, 3);
    EXPECT_EQ(r.out, "hi\n");
    EXPECT_EQ(r.err, "err\n");
    r = run_bin({OPCA_EXEC_BIN, "--", "/bin/cat"}, "abc");
    EXPECT_EQ(r.out, "abc");

    // Wall-clock limit: the whole process group goes.
    const auto t0 = std::chrono::steady_clock::now();
    r = run_bin({OPCA_EXEC_BIN, "--timeout-ms", "300", "--", "/bin/sh", "-c", "sleep 30 & sleep 30"});
    EXPECT_EQ(r.exit_code, 124);
    EXPECT_LT(std::chrono::steady_clock::now() - t0, 10s);

    // No network: a TCP connection to a listener on this machine never arrives.
    const int ls = ::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
    ASSERT_GE(ls, 0);
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    ASSERT_EQ(::bind(ls, reinterpret_cast<sockaddr*>(&a), sizeof a), 0);
    ASSERT_EQ(::listen(ls, 4), 0);
    socklen_t alen = sizeof a;
    ::getsockname(ls, reinterpret_cast<sockaddr*>(&a), &alen);
    const std::string port = std::to_string(ntohs(a.sin_port));
    if (::access("/bin/bash", X_OK) == 0) {
        r = run_bin({OPCA_EXEC_BIN, "--", "/bin/bash", "-c", "exec 3<>/dev/tcp/127.0.0.1/" + port + " && echo connected"});
        EXPECT_NE(r.exit_code, 0);
        EXPECT_EQ(r.out.find("connected"), std::string::npos);
    }
    if (::access("/usr/bin/python3", X_OK) == 0) {
        r = run_bin({OPCA_EXEC_BIN, "--", "/usr/bin/python3", "-I", "-c",
                     "import socket\ntry:\n    socket.create_connection(('127.0.0.1', " + port +
                         "), timeout=2)\n    print('connected')\nexcept OSError as e:\n    print('blocked', e.errno)\n"});
        EXPECT_EQ(r.exit_code, 0) << r.err;
        EXPECT_NE(r.out.find("blocked"), std::string::npos) << r.out;
        // Address-space limit.
        r = run_bin({OPCA_EXEC_BIN, "--mem-mb", "256", "--", "/usr/bin/python3", "-I", "-c", "x = bytearray(1 << 30)"});
        EXPECT_NE(r.exit_code, 0);
        EXPECT_NE(r.err.find("MemoryError"), std::string::npos) << r.err;
    }
    pollfd pfd{ls, POLLIN, 0};
    EXPECT_EQ(::poll(&pfd, 1, 0), 0) << "a confined program reached the listener";
    ::close(ls);

    EXPECT_EQ(run_bin({OPCA_EXEC_BIN, "--", "sh", "-c", "true"}).exit_code, 125);  // relative program
    EXPECT_EQ(run_bin({OPCA_EXEC_BIN, "--timeout-ms", "x", "--", "/bin/true"}).exit_code, 125);
}

}  // namespace
