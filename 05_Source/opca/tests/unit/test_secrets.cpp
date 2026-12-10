#include "opca/secrets/secrets.hpp"

#include <gtest/gtest.h>

namespace {

using namespace opca::secrets;

std::vector<std::string> rules(std::string_view text) {
    std::vector<std::string> out;
    for (const auto& f : scan(text)) out.push_back(f.rule);
    return out;
}

std::string value_of(std::string_view text, const Finding& f) { return std::string(text.substr(f.begin, f.end - f.begin)); }

TEST(Secrets, ProviderTokens) {
    const std::string text =
        "aws = AKIAIOSFODNN7EXAMPLE\n"
        "gh = ghp_aBcDeFgHiJkLmNoPqRsTuVwXyZ0123456789\n"
        "gl: glpat-abcdefghij0123456789\n"
        "slack(xoxb-1234567890-abcdefghij)\n"
        "g = AIzaSyA1234567890abcdefghijklmnopqrstuv\n"
        "s = sk_live_4eC39HqLyjWDarjtT1zdp7dc\n"
        "o = sk-proj-abcdefghijklmnopqrstuvwxyz0123456789AB\n"
        "k = opca_0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef\n"
        "t = eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U\n";
    const auto f = scan(text);
    ASSERT_EQ(f.size(), 9u) << ::testing::PrintToString(rules(text));
    EXPECT_EQ(f[0].rule, "aws_access_key_id");
    EXPECT_EQ(value_of(text, f[0]), "AKIAIOSFODNN7EXAMPLE");
    EXPECT_EQ(f[0].line, 1);
    EXPECT_EQ(f[0].column, 7);
    EXPECT_EQ(f[1].rule, "github_token");
    EXPECT_EQ(f[2].rule, "gitlab_token");
    EXPECT_EQ(f[3].rule, "slack_token");
    EXPECT_EQ(f[4].rule, "google_api_key");
    EXPECT_EQ(f[5].rule, "stripe_key");
    EXPECT_EQ(f[6].rule, "llm_api_key");
    EXPECT_EQ(f[7].rule, "opca_key");
    EXPECT_EQ(f[8].rule, "jwt");
    EXPECT_EQ(f[8].line, 9);
}

TEST(Secrets, TokenBoundariesMatter) {
    EXPECT_TRUE(scan("XAKIAIOSFODNN7EXAMPLE").empty());         // glued to a word
    EXPECT_TRUE(scan("AKIAIOSFODNN7EXAMPLEXYZ").empty());       // too long for an access key id
    EXPECT_TRUE(scan("ghp_short").empty());
    EXPECT_TRUE(scan("opca_0123").empty());
}

TEST(Secrets, PrivateKeyBlocks) {
    const std::string text = "x = 1\n-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA\nabc\n-----END RSA PRIVATE KEY-----\ny = 2\n";
    const auto f = scan(text);
    ASSERT_EQ(f.size(), 1u);
    EXPECT_EQ(f[0].rule, "private_key");
    EXPECT_EQ(f[0].line, 2);
    const auto red = redact(text, f);
    EXPECT_EQ(red, "x = 1\n<redacted:private_key>\ny = 2\n");
    EXPECT_TRUE(scan("-----BEGIN CERTIFICATE-----\nMIIB\n-----END CERTIFICATE-----\n").empty());
    EXPECT_EQ(rules("-----BEGIN OPENSSH PRIVATE KEY-----\nb3BlbnNzaC1rZXk"), std::vector<std::string>{"private_key"});  // unterminated
}

TEST(Secrets, CredentialAssignmentsAcrossLanguages) {
    struct Case {
        const char* text;
        const char* value;
    };
    const Case cases[] = {
        {R"(const char* kDbPassword = "Tr0ub4dor&3";)", "Tr0ub4dor&3"},
        {R"(std::string api_key{"9f8e7d6c5b4a"};)", "9f8e7d6c5b4a"},
        {R"(#define API_SECRET "s3cr3t-v4lue")", "s3cr3t-v4lue"},
        {R"(password = 'hunter2hunter2')", "hunter2hunter2"},
        {R"(conn = connect(host, password="pa55word!"))", "pa55word!"},
        {R"(user.setPassword("letmein123");)", "letmein123"},
        {R"(  "client_secret": "abc123def456",)", "abc123def456"},
        {R"(token := "f00dfeedcafe")", "f00dfeedcafe"},
        {R"(if (auth_token == "debug-override-77") {)", "debug-override-77"},
        {R"(config["db_password"] = "rootroot";)", "rootroot"},
        {"DB_PASSWORD=supersecret99", "supersecret99"},
        {"export AWS_SECRET_ACCESS_KEY=wJalrXUtnFEMI/K7MDENG", "wJalrXUtnFEMI/K7MDENG"},
        {"  password: s3cr3t-yaml", "s3cr3t-yaml"},
        {"postgres://app:Pg-Pass-2024@db.internal:5432/app", "Pg-Pass-2024"},
    };
    for (const auto& c : cases) {
        const std::string text = c.text;
        const auto f = scan(text);
        ASSERT_EQ(f.size(), 1u) << text << " -> " << ::testing::PrintToString(rules(text));
        EXPECT_EQ(value_of(text, f[0]), c.value) << text;
    }
}

TEST(Secrets, OrdinaryCodeIsNotFlagged) {
    const char* clean[] = {
        "int max_tokens = 64;",
        R"(auto tokens = tokenizer.encode("hello world");)",
        R"(std::string prompt = "Enter your password:";)",
        R"(if (token == nullptr) return;)",
        R"(password = request.form["password"])",
        R"(secret = os.environ.get("APP_SECRET"))",
        R"(const token = await getToken();)",
        R"(api_key = "${API_KEY}")",
        R"(password: "<your password here>")",
        R"(PASSWORD = "********")",
        R"(token_type = "bearer_token")",
        "password = get_password()",
        "  secret: ${VAULT_SECRET}",
        "password_hint = forgot",
        R"(log.info("token refreshed for user {}", user);)",
        R"(url = "https://example.com/oauth/token")",
        "SECRET_NAME=prod-db-credentials-v2",
    };
    for (const char* c : clean) EXPECT_TRUE(scan(c).empty()) << c << " -> " << ::testing::PrintToString(rules(c));
}

TEST(Secrets, HighEntropyStringsAreLowConfidence) {
    const std::string text = R"(const char* blob = "Zm9vYmFyYmF6cXV4MTIzNDU2Nzg5MEFCQ0RFRkdISUpL";)";
    const auto f = scan(text);
    ASSERT_EQ(f.size(), 1u);
    EXPECT_EQ(f[0].rule, "high_entropy");
    EXPECT_FALSE(f[0].high_confidence);
    EXPECT_TRUE(scan(R"(const char* msg = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";)").empty());
    EXPECT_TRUE(scan(R"(name = "ThisIsAVeryLongIdentifierLikeStringValue")").empty());
    // A specific rule wins the label when it overlaps an entropy hit.
    const std::string gh = R"(x = "ghp_aBcDeFgHiJkLmNoPqRsTuVwXyZ0123456789")";
    ASSERT_EQ(scan(gh).size(), 1u);
    EXPECT_EQ(scan(gh)[0].rule, "github_token");
    EXPECT_TRUE(scan(gh)[0].high_confidence);
}

TEST(Secrets, RedactionKeepsTheRestIntact) {
    const std::string text = "a = 1\napi_key = \"0123456789ab\"\nb = AKIAIOSFODNN7EXAMPLE end\n";
    size_t n = 0;
    const std::string red = redact_all(text, &n);
    EXPECT_EQ(n, 2u);
    EXPECT_EQ(red, "a = 1\napi_key = \"<redacted:assignment>\"\nb = <redacted:aws_access_key_id> end\n");
    EXPECT_EQ(redact_all("nothing here"), "nothing here");
    EXPECT_NEAR(entropy("abcd"), 2.0, 1e-9);
    EXPECT_EQ(entropy(""), 0.0);
}

TEST(Secrets, LinearOnLargeAndHostileInputs) {
    std::string big(2u << 20, 'A');  // 2 MiB of a token-ish character
    big += "\"";
    std::string quotes(200000, '"');
    std::string eyj;
    for (int i = 0; i < 50000; ++i) eyj += "eyJ.";
    const auto t0 = std::chrono::steady_clock::now();
    (void)scan(big);
    (void)scan(quotes);
    (void)scan(eyj);
    EXPECT_LT(std::chrono::steady_clock::now() - t0, std::chrono::seconds(5));
}

}  // namespace
