#include "opca/pki/pki.hpp"

#include <openssl/bio.h>
#include <openssl/evp.h>
#include <openssl/pem.h>
#include <openssl/rand.h>
#include <openssl/x509.h>
#include <openssl/x509v3.h>

#include <sys/stat.h>

#include <fstream>
#include <memory>
#include <sstream>
#include <stdexcept>

namespace opca::pki {
namespace {

struct KeyFree { void operator()(EVP_PKEY* k) const { EVP_PKEY_free(k); } };
struct CertFree { void operator()(X509* c) const { X509_free(c); } };
struct BioFree { void operator()(BIO* b) const { BIO_free(b); } };
using Key = std::unique_ptr<EVP_PKEY, KeyFree>;
using Cert = std::unique_ptr<X509, CertFree>;
using Bio = std::unique_ptr<BIO, BioFree>;

void check(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(std::string("OpenSSL: ") + what + " failed");
}

std::string to_pem(X509* cert) {
    Bio b(BIO_new(BIO_s_mem()));
    check(b && PEM_write_bio_X509(b.get(), cert) == 1, "PEM_write_bio_X509");
    char* data = nullptr;
    const long n = BIO_get_mem_data(b.get(), &data);
    return std::string(data, static_cast<size_t>(n));
}

std::string to_pem(EVP_PKEY* key) {
    Bio b(BIO_new(BIO_s_mem()));
    check(b && PEM_write_bio_PrivateKey(b.get(), key, nullptr, nullptr, 0, nullptr, nullptr) == 1, "PEM_write_bio_PrivateKey");
    char* data = nullptr;
    const long n = BIO_get_mem_data(b.get(), &data);
    return std::string(data, static_cast<size_t>(n));
}

Cert cert_from_pem(const std::string& pem) {
    Bio b(BIO_new_mem_buf(pem.data(), static_cast<int>(pem.size())));
    check(b != nullptr, "BIO_new_mem_buf");
    return Cert(PEM_read_bio_X509(b.get(), nullptr, nullptr, nullptr));
}

Key key_from_pem(const std::string& pem) {
    Bio b(BIO_new_mem_buf(pem.data(), static_cast<int>(pem.size())));
    check(b != nullptr, "BIO_new_mem_buf");
    return Key(PEM_read_bio_PrivateKey(b.get(), nullptr, nullptr, nullptr));
}

void add_ext(X509* cert, X509* issuer, int nid, const std::string& value) {
    X509V3_CTX ctx;
    X509V3_set_ctx_nodb(&ctx);
    X509V3_set_ctx(&ctx, issuer, cert, nullptr, nullptr, 0);
    X509_EXTENSION* ext = X509V3_EXT_conf_nid(nullptr, &ctx, nid, value.c_str());
    check(ext != nullptr, "X509V3_EXT_conf_nid");
    const bool ok = X509_add_ext(cert, ext, -1) == 1;
    X509_EXTENSION_free(ext);
    check(ok, "X509_add_ext");
}

Cert build(EVP_PKEY* key, const std::string& cn, X509* issuer, EVP_PKEY* issuer_key, int days) {
    Cert cert(X509_new());
    check(cert != nullptr, "X509_new");
    check(X509_set_version(cert.get(), 2) == 1, "X509_set_version");
    unsigned char serial[16];
    check(RAND_bytes(serial, sizeof serial) == 1, "RAND_bytes");
    serial[0] &= 0x7F;  // positive
    BIGNUM* bn = BN_bin2bn(serial, sizeof serial, nullptr);
    check(bn != nullptr && BN_to_ASN1_INTEGER(bn, X509_get_serialNumber(cert.get())) != nullptr, "serial");
    BN_free(bn);
    X509_gmtime_adj(X509_getm_notBefore(cert.get()), -300);
    X509_gmtime_adj(X509_getm_notAfter(cert.get()), static_cast<long>(days) * 24L * 3600L);
    check(X509_set_pubkey(cert.get(), key) == 1, "X509_set_pubkey");
    X509_NAME* name = X509_get_subject_name(cert.get());
    check(X509_NAME_add_entry_by_txt(name, "CN", MBSTRING_UTF8, reinterpret_cast<const unsigned char*>(cn.c_str()), -1, -1,
                                     0) == 1,
          "subject");
    check(X509_set_issuer_name(cert.get(), X509_get_subject_name(issuer ? issuer : cert.get())) == 1, "issuer");
    (void)issuer_key;
    return cert;
}

}  // namespace

Pem make_ca(const std::string& cn, int days) {
    Key key(EVP_EC_gen("P-256"));
    check(key != nullptr, "EVP_EC_gen");
    Cert cert = build(key.get(), cn, nullptr, nullptr, days);
    add_ext(cert.get(), cert.get(), NID_basic_constraints, "critical,CA:TRUE,pathlen:0");
    add_ext(cert.get(), cert.get(), NID_key_usage, "critical,keyCertSign,cRLSign");
    add_ext(cert.get(), cert.get(), NID_subject_key_identifier, "hash");
    check(X509_sign(cert.get(), key.get(), EVP_sha256()) > 0, "X509_sign");
    return {to_pem(cert.get()), to_pem(key.get())};
}

Pem issue(const Pem& ca, const std::string& cn, Usage usage, const std::vector<std::string>& sans, int days) {
    Cert ca_cert = cert_from_pem(ca.cert);
    Key ca_key = key_from_pem(ca.key);
    if (!ca_cert || !ca_key) throw std::runtime_error("cannot read the CA certificate or key");
    if (usage == Usage::Server && sans.empty()) throw std::invalid_argument("a server certificate needs a DNS: or IP: name");
    Key key(EVP_EC_gen("P-256"));
    check(key != nullptr, "EVP_EC_gen");
    Cert cert = build(key.get(), cn, ca_cert.get(), ca_key.get(), days);
    add_ext(cert.get(), ca_cert.get(), NID_basic_constraints, "critical,CA:FALSE");
    add_ext(cert.get(), ca_cert.get(), NID_key_usage, "critical,digitalSignature");
    add_ext(cert.get(), ca_cert.get(), NID_ext_key_usage, usage == Usage::Server ? "serverAuth" : "clientAuth");
    add_ext(cert.get(), ca_cert.get(), NID_authority_key_identifier, "keyid:always");
    if (!sans.empty()) {
        std::string list;
        for (const auto& s : sans) {
            if (s.rfind("DNS:", 0) != 0 && s.rfind("IP:", 0) != 0) {
                throw std::invalid_argument("subject alternative names look like DNS:host or IP:10.0.0.5, not '" + s + "'");
            }
            list += (list.empty() ? "" : ",") + s;
        }
        add_ext(cert.get(), ca_cert.get(), NID_subject_alt_name, list);
    }
    check(X509_sign(cert.get(), ca_key.get(), EVP_sha256()) > 0, "X509_sign");
    return {to_pem(cert.get()), to_pem(key.get())};
}

std::string subject_cn(const std::string& cert_pem) {
    Cert cert = cert_from_pem(cert_pem);
    if (!cert) return {};
    char buf[256];
    const int n = X509_NAME_get_text_by_NID(X509_get_subject_name(cert.get()), NID_commonName, buf, sizeof buf);
    return n > 0 ? std::string(buf, static_cast<size_t>(n)) : std::string();
}

void write_file(const std::string& path, const std::string& content, bool private_key) {
    {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        if (!out) throw std::runtime_error("cannot write " + path);
        out << content;
        if (!out) throw std::runtime_error("cannot write " + path);
    }
    ::chmod(path.c_str(), private_key ? 0600 : 0644);
}

std::string read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot read " + path);
    std::stringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

}  // namespace opca::pki
