#include "opca/context/config.hpp"
#include "opca/gateway/config.hpp"
#include "opca/inferd/config.hpp"
#include "opca/review/config.hpp"
#include "test_env.hpp"

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <filesystem>
#include <fstream>
#include <regex>
#include <set>
#include <sstream>

namespace {

using opca::inferd::Config;
using opca::inferd::ConfigError;
using opca::inferd::parse_config;
using opca::inferd::SeccompMode;

const char* kMinimal = R"(
[[models]]
id = "m"
roles = ["fim", "chat"]
path = "models/m.gguf"
)";

TEST(Config, DefaultsAndRelativePaths) {
    const Config c = parse_config(kMinimal, "/srv/opca");
    ASSERT_EQ(c.models.size(), 1u);
    EXPECT_EQ(c.models[0].path, "/srv/opca/models/m.gguf");
    EXPECT_EQ(c.server.host, "127.0.0.1");
    EXPECT_EQ(c.server.port, 8081);
    EXPECT_EQ(c.seccomp, SeccompMode::Required);
    EXPECT_EQ(c.models[0].slots, 4);
    EXPECT_EQ(c.models[0].kv_type, "q8_0");
    EXPECT_EQ(c.fim.default_n_predict, 64);
    EXPECT_EQ(c.engine.chat_max_stall_ms, 100);
    EXPECT_EQ(c.model_for_role("chat"), &c.models[0]);
    EXPECT_EQ(c.model_for_role("embed"), nullptr);
}

TEST(Config, FullConfig) {
    const Config c = parse_config(R"(
log_level = "debug"
log_json = true
[server]
host = "0.0.0.0"
port = 9000
threads = 32
max_body_bytes = 1048576
api_key_file = "/run/secrets/keys"
[server.tls]
enabled = true
cert_file = "tls/cert.pem"
key_file = "tls/key.pem"
client_ca_file = "tls/ca.pem"
[engine]
chat_max_stall_ms = 80
cache_reuse_min_chunk = 0
[fim]
max_prefix_tokens = 2048
cold_prefill_budget_ms = 0
repo_name = "acme"
[security]
seccomp = "strict"
[[models]]
id = "fim"
roles = ["fim", "completion"]
path = "/m/fim.gguf"
sha256 = "abc"
slots = 6
[[models.lora]]
path = "lora.gguf"
scale = 0.75
[[models]]
id = "chat"
roles = ["chat", "review"]
path = "/m/chat.gguf"
flash_attn = "off"
[[models]]
id = "embed"
roles = ["embed"]
embedding = true
pooling = "last"
path = "/m/embed.gguf"
n_batch = 1024
max_input_tokens = 1024
)",
                                  "/etc/opca");
    EXPECT_EQ(c.log_level, "debug");
    EXPECT_TRUE(c.log_json);
    EXPECT_EQ(c.server.port, 9000);
    EXPECT_EQ(c.server.tls.cert_file, "/etc/opca/tls/cert.pem");
    EXPECT_EQ(c.server.api_key_file, "/run/secrets/keys");
    EXPECT_EQ(c.engine.cache_reuse_min_chunk, 0);
    EXPECT_EQ(c.fim.repo_name, "acme");
    EXPECT_EQ(c.seccomp, SeccompMode::Strict);
    ASSERT_EQ(c.models.size(), 3u);
    ASSERT_EQ(c.models[0].lora.size(), 1u);
    EXPECT_EQ(c.models[0].lora[0].path, "/etc/opca/lora.gguf");
    EXPECT_FLOAT_EQ(c.models[0].lora[0].scale, 0.75f);
    EXPECT_EQ(c.model_for_role("review")->id, "chat");
    EXPECT_TRUE(c.model_for_role("embed")->embedding);
    EXPECT_EQ(c.model_by_id("fim")->slots, 6);
}

void expect_error(const std::string& toml, const std::string& fragment) {
    try {
        parse_config(toml);
        ADD_FAILURE() << "expected an error containing '" << fragment << "'";
    } catch (const ConfigError& e) {
        EXPECT_NE(std::string(e.what()).find(fragment), std::string::npos) << e.what();
    }
}

TEST(Config, Errors) {
    expect_error("", "[[models]]");
    expect_error("[[models]]\nid='a'\nroles=['fim']\n", ".path is required");
    expect_error("[[models]]\nid='a'\nroles=['poetry']\npath='x'\n", "unknown role 'poetry'");
    expect_error("[[models]]\nid='a'\nroles=[]\npath='x'\n", "at least one role");
    expect_error("[[models]]\nid='a'\nroles=['fim']\npath='x'\n[[models]]\nid='b'\nroles=['fim']\npath='y'\n",
                 "role 'fim' is assigned to more than one model");
    expect_error("[[models]]\nid='a'\nroles=['fim']\npath='x'\n[[models]]\nid='a'\nroles=['chat']\npath='y'\n",
                 "duplicate model id");
    expect_error("[[models]]\nid='a'\nroles=['embed']\npath='x'\n", "embed role and embedding = true go together");
    expect_error("[[models]]\nid='a'\nroles=['fim']\npath='x'\nkv_type='q5'\n", "kv_type");
    expect_error("[[models]]\nid='a'\nroles=['fim']\npath='x'\nslots=0\n", "slots must be 1-64");
    expect_error("[[models]]\nid='a'\nroles=['fim']\npath='x'\nslots='many'\n", "wrong type");
    expect_error("[server.tls]\nenabled=true\n[[models]]\nid='a'\nroles=['fim']\npath='x'\n", "cert_file and key_file");
    expect_error("[security]\nseccomp='sometimes'\n[[models]]\nid='a'\nroles=['fim']\npath='x'\n", "security.seccomp");
    expect_error("log_level='loud'\n[[models]]\nid='a'\nroles=['fim']\npath='x'\n", "log_level");
    expect_error("[[models]\n", "parse error");
}

TEST(Config, ShippedExamplesParse) {
    namespace fs = std::filesystem;
    int n = 0;
    std::vector<fs::directory_entry> entries;
    for (const char* dir : {"config", "deploy/config"}) {  // examples and the container configurations
        for (const auto& e : fs::directory_iterator(fs::path(OPCA_SOURCE_DIR) / dir)) entries.push_back(e);
    }
    for (const auto& e : entries) {
        if (e.path().extension() != ".toml") continue;
        SCOPED_TRACE(e.path().string());
        const std::string name = e.path().filename().string();
        if (name.rfind("gateway", 0) == 0) {
            EXPECT_NO_THROW(opca::gateway::load_config(e.path().string()));
        } else if (name.rfind("context", 0) == 0) {
            EXPECT_NO_THROW(opca::context::load_config(e.path().string()));
        } else if (name.rfind("review", 0) == 0) {
            EXPECT_NO_THROW(opca::review::load_config(e.path().string()));
        } else {
            EXPECT_NO_THROW(opca::inferd::load_config(e.path().string()));
        }
        ++n;
    }
    EXPECT_GE(n, 9);
}

std::string slurp(const std::filesystem::path& p) {
    std::ifstream in(p, std::ios::binary);
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

// The IDE files only ever point at the gateway, and keep the extensions from starting, downloading or
// reporting anything themselves.
TEST(IdeConfigs, PointOnlyAtTheGatewayAndTurnTelemetryOff) {
    namespace fs = std::filesystem;
    const fs::path ide = fs::path(OPCA_SOURCE_DIR) / "ide";
    const std::regex url(R"(https?://([A-Za-z0-9.\-\[\]:]+))");
    int files = 0;
    for (const auto& e : fs::recursive_directory_iterator(ide)) {
        if (!e.is_regular_file()) continue;
        SCOPED_TRACE(e.path().string());
        const std::string text = slurp(e.path());
        for (auto it = std::sregex_iterator(text.begin(), text.end(), url); it != std::sregex_iterator(); ++it) {
            const std::string host = (*it)[1].str();
            const bool gateway = host.rfind("opca.internal", 0) == 0;
            const bool loopback = host.rfind("127.0.0.1", 0) == 0 || host.rfind("localhost", 0) == 0 || host.rfind("[::1]", 0) == 0;
            EXPECT_TRUE(gateway || loopback) << "unexpected host " << host;
        }
        ++files;
    }
    EXPECT_GE(files, 5);

    const auto llama = nlohmann::json::parse(slurp(ide / "vscode" / "settings.llama-vscode.jsonc"), nullptr, true, true);
    EXPECT_EQ(llama["llama-vscode.endpoint"], "https://opca.internal:8443");
    EXPECT_EQ(llama["telemetry.telemetryLevel"], "off");
    EXPECT_EQ(llama["llama-vscode.ask_install_llamacpp"], false);
    for (const char* k : {"launch_completion", "launch_chat", "launch_embeddings", "launch_tools", "launch_training_completion",
                          "launch_training_chat", "endpoint_tools"}) {
        EXPECT_EQ(llama[std::string("llama-vscode.") + k], "") << k;
    }
    EXPECT_EQ(llama["chat.disableAIFeatures"], true);  // no Copilot suggestions next to OPCA's
    EXPECT_EQ(llama["github.copilot.enable"]["*"], false);
    const auto cont = nlohmann::json::parse(slurp(ide / "vscode" / "settings.continue.jsonc"), nullptr, true, true);
    EXPECT_EQ(cont["continue.telemetryEnabled"], false);
    EXPECT_EQ(cont["chat.disableAIFeatures"], true);
    EXPECT_EQ(cont["telemetry.telemetryLevel"], "off");

    const std::string yaml = slurp(ide / "continue" / "config.yaml");
    EXPECT_NE(yaml.find("provider: llama.cpp"), std::string::npos);
    EXPECT_NE(yaml.find("apiBase: https://opca.internal:8443/ "), std::string::npos);  // the trailing slash
    EXPECT_NE(yaml.find("X-OPCA-Context: repo"), std::string::npos);
    EXPECT_EQ(yaml.find("provider: docs"), std::string::npos);
    EXPECT_EQ(yaml.find("provider: web"), std::string::npos);
    EXPECT_EQ(yaml.find("provider: url"), std::string::npos);
}

}  // namespace
