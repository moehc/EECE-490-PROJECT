#include "opca/gateway/config.hpp"

#include <gtest/gtest.h>

namespace {

using namespace opca::gateway;

const char* kMinimal = R"(
[server]
host = "127.0.0.1"
allow_plaintext = true
[server.tls]
enabled = false
[auth]
key_file = "users.keys"
[audit]
path = "audit.jsonl"
[[backends]]
name = "gpu0"
url = "http://10.0.0.5:8081"
roles = ["completion", "chat", "embed"]
)";

Config parse_with(const std::string& extra) { return parse_config(std::string(kMinimal) + extra, "/etc/opca"); }

TEST(GatewayConfig, MinimalWithDefaults) {
    const Config c = parse_config(kMinimal, "/etc/opca");
    EXPECT_EQ(c.server.port, 8443);
    EXPECT_EQ(c.auth.mode, AuthMode::Key);
    EXPECT_EQ(c.auth.key_file, "/etc/opca/users.keys");  // relative to the config file
    EXPECT_EQ(c.audit.path, "/etc/opca/audit.jsonl");
    EXPECT_EQ(c.sandbox, opca::sandbox::Mode::Required);
    ASSERT_EQ(c.backends.size(), 1u);
    const auto& b = c.backends[0];
    EXPECT_EQ(b.scheme, "http");
    EXPECT_EQ(b.host, "10.0.0.5");
    EXPECT_EQ(b.port, 8081);
    EXPECT_EQ(b.roles.size(), 3u);
    EXPECT_EQ(c.limits.max_tokens_per_request, 2048);
    EXPECT_EQ(&c.limits_for("anyone"), &c.limits);
}

TEST(GatewayConfig, PlaintextOnlyOnLoopbackAndOnlyWhenAllowed) {
    std::string no_allow = kMinimal;
    no_allow.replace(no_allow.find("allow_plaintext = true"), 22, "allow_plaintext = false");
    EXPECT_THROW(parse_config(no_allow), ConfigError);
    std::string public_host = kMinimal;
    public_host.replace(public_host.find("127.0.0.1"), 9, "0.0.0.0");
    try {
        parse_config(public_host);
        FAIL() << "plaintext on 0.0.0.0 must be refused";
    } catch (const ConfigError& e) {
        EXPECT_NE(std::string(e.what()).find("loopback"), std::string::npos);
    }
}

TEST(GatewayConfig, TlsNeedsCertificateAndCertAuthNeedsClientCa) {
    const std::string tls = R"(
[server]
host = "0.0.0.0"
[server.tls]
cert_file = "/tls/gw.pem"
key_file = "/tls/gw-key.pem"
[auth]
mode = "key_and_cert"
key_file = "/k"
[[backends]]
name = "a"
url = "https://inferd:8081"
roles = ["chat"]
ca_file = "/tls/ca.pem"
)";
    EXPECT_THROW(parse_config(tls), ConfigError);  // no client_ca_file for key_and_cert
    std::string with_ca = tls;
    with_ca.insert(with_ca.find("[auth]"), "client_ca_file = \"/tls/ca.pem\"\n");
    // The insert lands in [server.tls] because it precedes [auth].
    const Config c = parse_config(with_ca);
    EXPECT_EQ(c.auth.mode, AuthMode::KeyAndCert);
    EXPECT_EQ(c.server.tls.client_ca_file, "/tls/ca.pem");
    EXPECT_EQ(c.backends[0].scheme, "https");
    EXPECT_EQ(c.backends[0].port, 8081);

    std::string no_cert = tls;
    no_cert.replace(no_cert.find("cert_file = \"/tls/gw.pem\"\n"), 26, "");
    EXPECT_THROW(parse_config(no_cert), ConfigError);
}

TEST(GatewayConfig, BackendUrls) {
    auto url = [](const std::string& u) {
        std::string t = kMinimal;
        t.replace(t.find("http://10.0.0.5:8081"), 20, u);
        return parse_config(t).backends.at(0);
    };
    EXPECT_EQ(url("https://[fd00::5]:9000").host, "fd00::5");
    EXPECT_EQ(url("https://[fd00::5]:9000").port, 9000);
    EXPECT_EQ(url("https://inferd").port, 443);
    EXPECT_EQ(url("http://inferd/").port, 80);
    EXPECT_THROW(url("http://inferd:8081/v1"), ConfigError);       // no path
    EXPECT_THROW(url("http://user:pw@inferd:8081"), ConfigError);  // no credentials
    EXPECT_THROW(url("ftp://inferd:21"), ConfigError);
    EXPECT_THROW(url("http://inferd:99999"), ConfigError);
    EXPECT_THROW(url("inferd:8081"), ConfigError);
}

TEST(GatewayConfig, Backends) {
    EXPECT_THROW(parse_with(R"(
[[backends]]
name = "gpu0"
url = "http://10.0.0.6:8081"
roles = ["chat"]
)"),
                 ConfigError);  // duplicate name
    EXPECT_THROW(parse_with(R"(
[[backends]]
name = "x"
url = "http://10.0.0.6:8081"
roles = ["fim"]
)"),
                 ConfigError);  // unknown role
    EXPECT_THROW(parse_with(R"(
[[backends]]
name = "x"
url = "http://10.0.0.6:8081"
roles = ["chat"]
ca_file = "/ca.pem"
)"),
                 ConfigError);  // TLS options on an http backend
    const Config c = parse_with(R"(
[[backends]]
name = "cpu"
url = "http://10.0.0.6:8082"
roles = ["completion"]
tier = 1
api_key_file = "secrets/cpu.key"
)");
    ASSERT_EQ(c.backends.size(), 2u);
    EXPECT_EQ(c.backends[1].tier, 1);
    EXPECT_EQ(c.backends[1].api_key_file, "/etc/opca/secrets/cpu.key");
    EXPECT_THROW(parse_config(R"(
[server]
host = "127.0.0.1"
allow_plaintext = true
[server.tls]
enabled = false
[auth]
key_file = "k"
)"),
                 ConfigError);  // no backends
}

TEST(GatewayConfig, UserLimitOverridesStartFromDefaults) {
    const Config c = parse_with(R"(
[limits]
requests_per_minute = 100
max_concurrent = 4
[limits.users.alice]
requests_per_minute = 1000
)");
    EXPECT_EQ(c.limits_for("bob").requests_per_minute, 100);
    EXPECT_EQ(c.limits_for("alice").requests_per_minute, 1000);
    EXPECT_EQ(c.limits_for("alice").max_concurrent, 4);
    EXPECT_THROW(parse_with("[limits]\nmax_concurrent = 0\n"), ConfigError);
}

TEST(GatewayConfig, RejectsUnknownKeysAndBadValues) {
    EXPECT_THROW(parse_with("[limits]\nrequest_per_minute = 5\n"), ConfigError);  // typo
    EXPECT_THROW(parse_with("[security]\nsandbox = \"maybe\"\n"), ConfigError);
    EXPECT_THROW(parse_with("[health]\ninterval_ms = 1\n"), ConfigError);
    EXPECT_THROW(parse_with("[audit]\npath = \"\"\n"), ConfigError);
    EXPECT_THROW(parse_with("[mystery]\nx = 1\n"), ConfigError);
    EXPECT_THROW(parse_config("not toml ["), ConfigError);
    const Config c = parse_with("[security]\nsandbox = \"strict\"\n[metrics]\nport = 9464\n");
    EXPECT_EQ(c.sandbox, opca::sandbox::Mode::Strict);
    EXPECT_EQ(c.metrics.port, 9464);
}

TEST(GatewayConfig, Roles) {
    Role r{};
    EXPECT_TRUE(parse_role("review", r));
    EXPECT_EQ(r, Role::Review);
    EXPECT_STREQ(role_name(Role::Embed), "embed");
    EXPECT_FALSE(parse_role("fim", r));
    EXPECT_TRUE(is_loopback_host("127.0.0.1"));
    EXPECT_TRUE(is_loopback_host("::1"));
    EXPECT_FALSE(is_loopback_host("0.0.0.0"));
}

}  // namespace
