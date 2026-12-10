#include "opca/common/sha256.hpp"
#include "opca/common/keys.hpp"
#include "test_env.hpp"

#include <gtest/gtest.h>

#include <stdexcept>

namespace {

using namespace opca;

TEST(Auth, ParsesKeyFile) {
    const std::string text = "# opca keys\n\n" + key_file_line("secret-one", "alice", false) + "\n" +
                             key_file_line("secret-two", "gateway", true) + "   # trusted\n";
    const KeyStore ks = KeyStore::parse(text);
    EXPECT_TRUE(ks.enabled());
    EXPECT_EQ(ks.size(), 2u);
    const ApiKey* a = ks.match("secret-one");
    ASSERT_NE(a, nullptr);
    EXPECT_EQ(a->name, "alice");
    EXPECT_FALSE(a->forward_scope);
    const ApiKey* g = ks.match("secret-two");
    ASSERT_NE(g, nullptr);
    EXPECT_TRUE(g->forward_scope);
    EXPECT_EQ(ks.match("secret-three"), nullptr);
    EXPECT_EQ(ks.match(""), nullptr);
}

TEST(Auth, StoresDigestsNotKeys) {
    const std::string line = key_file_line("hunter2", "bob", false);
    EXPECT_EQ(line.find("hunter2"), std::string::npos);
    EXPECT_EQ(line, opca::sha256_hex("hunter2") + " bob");
}

TEST(Auth, UppercaseDigestsMatch) {
    std::string digest = opca::sha256_hex("k");
    for (auto& c : digest) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    EXPECT_NE(KeyStore::parse(digest + " carol\n").match("k"), nullptr);
}

TEST(Auth, RejectsMalformedLines) {
    const std::string d = opca::sha256_hex("x");
    EXPECT_THROW(KeyStore::parse("not-a-digest alice\n"), std::runtime_error);
    EXPECT_THROW(KeyStore::parse(d + "\n"), std::runtime_error);
    EXPECT_THROW(KeyStore::parse(d + " bad/name\n"), std::runtime_error);
    EXPECT_THROW(KeyStore::parse(d + " alice admin\n"), std::runtime_error);
    EXPECT_THROW(KeyStore::parse(d + " alice forward-scope extra\n"), std::runtime_error);
    EXPECT_THROW(KeyStore::parse(d + " alice\n" + d + " bob\n"), std::runtime_error);
}

TEST(Auth, LoadRequiresAtLeastOneKey) {
    opca::testing::TempDir dir;
    opca::testing::write_file(dir.file("keys"), "# empty\n");
    EXPECT_THROW(KeyStore::load(dir.file("keys")), std::runtime_error);
    EXPECT_THROW(KeyStore::load(dir.file("missing")), std::runtime_error);
}

TEST(Auth, BearerToken) {
    EXPECT_EQ(bearer_token("Bearer abc"), "abc");
    EXPECT_EQ(bearer_token("bearer  abc "), "abc");
    EXPECT_EQ(bearer_token("Basic abc"), "");
    EXPECT_EQ(bearer_token("Bearer "), "");
    EXPECT_EQ(bearer_token(""), "");
}

TEST(Auth, ScopeAlphabet) {
    EXPECT_TRUE(valid_scope("user:alice@example.com"));
    EXPECT_TRUE(valid_scope("team-a_1.x"));
    EXPECT_FALSE(valid_scope(""));
    EXPECT_FALSE(valid_scope("a b"));
    EXPECT_FALSE(valid_scope("a\nb"));
    EXPECT_FALSE(valid_scope(std::string(129, 'a')));
}

}  // namespace
