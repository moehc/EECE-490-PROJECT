#include "opca/common/keys.hpp"
#include "opca/pki/pki.hpp"

#include <openssl/pem.h>
#include <openssl/x509.h>
#include <openssl/x509v3.h>

#include <gtest/gtest.h>

#include <set>

namespace {

using namespace opca::pki;

X509* load(const std::string& pem) {
    BIO* b = BIO_new_mem_buf(pem.data(), static_cast<int>(pem.size()));
    X509* c = PEM_read_bio_X509(b, nullptr, nullptr, nullptr);
    BIO_free(b);
    return c;
}

// Verifies `leaf` against `ca` for the given purpose (X509_PURPOSE_SSL_SERVER / _CLIENT).
bool verifies(const std::string& ca_pem, const std::string& leaf_pem, int purpose) {
    X509* ca = load(ca_pem);
    X509* leaf = load(leaf_pem);
    X509_STORE* store = X509_STORE_new();
    X509_STORE_add_cert(store, ca);
    X509_STORE_CTX* ctx = X509_STORE_CTX_new();
    X509_STORE_CTX_init(ctx, store, leaf, nullptr);
    X509_STORE_CTX_set_purpose(ctx, purpose);
    const bool ok = X509_verify_cert(ctx) == 1;
    X509_STORE_CTX_free(ctx);
    X509_STORE_free(store);
    X509_free(leaf);
    X509_free(ca);
    return ok;
}

TEST(Pki, IssuesServerAndClientCertificatesForTheirPurpose) {
    const Pem ca = make_ca("test CA", 30);
    const Pem server = issue(ca, "gateway", Usage::Server, {"DNS:opca.internal", "IP:10.0.0.5"}, 30);
    const Pem client = issue(ca, "alice", Usage::Client, {}, 30);
    EXPECT_EQ(subject_cn(ca.cert), "test CA");
    EXPECT_EQ(subject_cn(server.cert), "gateway");
    EXPECT_EQ(subject_cn(client.cert), "alice");
    EXPECT_TRUE(verifies(ca.cert, server.cert, X509_PURPOSE_SSL_SERVER));
    EXPECT_TRUE(verifies(ca.cert, client.cert, X509_PURPOSE_SSL_CLIENT));
    EXPECT_FALSE(verifies(ca.cert, client.cert, X509_PURPOSE_SSL_SERVER));  // a developer cert cannot impersonate a server
    const Pem other = make_ca("other CA", 30);
    EXPECT_FALSE(verifies(other.cert, client.cert, X509_PURPOSE_SSL_CLIENT));
    EXPECT_NE(server.key.find("PRIVATE KEY"), std::string::npos);
}

TEST(Pki, ServerCertificatesNeedWellFormedNames) {
    const Pem ca = make_ca("test CA", 30);
    EXPECT_THROW(issue(ca, "gateway", Usage::Server, {}, 30), std::invalid_argument);
    EXPECT_THROW(issue(ca, "gateway", Usage::Server, {"opca.internal"}, 30), std::invalid_argument);
    EXPECT_THROW(issue(Pem{"junk", "junk"}, "x", Usage::Client, {}, 30), std::runtime_error);
    EXPECT_EQ(subject_cn("not a certificate"), "");
}

TEST(Keys, GeneratedKeysAreLongRandomAndAccepted) {
    std::set<std::string> seen;
    for (int i = 0; i < 50; ++i) {
        const auto k = opca::generate_key();
        EXPECT_EQ(k.size(), 5u + 64u);
        EXPECT_EQ(k.rfind("opca_", 0), 0u);
        EXPECT_TRUE(seen.insert(k).second);
    }
    const auto k = opca::generate_key();
    const auto store = opca::KeyStore::parse(opca::key_file_line(k, "alice", false) + "\n");
    ASSERT_NE(store.match(k), nullptr);
    EXPECT_EQ(store.match(k)->name, "alice");
    EXPECT_TRUE(opca::valid_client_name("alice.smith@team"));
    EXPECT_FALSE(opca::valid_client_name("alice smith"));
    EXPECT_FALSE(opca::valid_client_name(""));
}

}  // namespace
