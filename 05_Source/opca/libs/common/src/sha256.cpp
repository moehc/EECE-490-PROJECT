#include "opca/common/sha256.hpp"

#include <openssl/evp.h>

#include <cctype>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <vector>

namespace opca {
namespace {

struct MdCtxDeleter {
    void operator()(EVP_MD_CTX* ctx) const { EVP_MD_CTX_free(ctx); }
};

std::string to_hex(const unsigned char* digest, unsigned int len) {
    static const char* k = "0123456789abcdef";
    std::string out;
    out.reserve(len * 2);
    for (unsigned int i = 0; i < len; ++i) {
        out += k[digest[i] >> 4];
        out += k[digest[i] & 0x0f];
    }
    return out;
}

std::unique_ptr<EVP_MD_CTX, MdCtxDeleter> new_ctx() {
    std::unique_ptr<EVP_MD_CTX, MdCtxDeleter> ctx(EVP_MD_CTX_new());
    if (!ctx || EVP_DigestInit_ex(ctx.get(), EVP_sha256(), nullptr) != 1) {
        throw std::runtime_error("sha256: OpenSSL digest init failed");
    }
    return ctx;
}

std::string finish(EVP_MD_CTX* ctx) {
    unsigned char digest[EVP_MAX_MD_SIZE];
    unsigned int len = 0;
    if (EVP_DigestFinal_ex(ctx, digest, &len) != 1) {
        throw std::runtime_error("sha256: OpenSSL digest final failed");
    }
    return to_hex(digest, len);
}

}  // namespace

std::string sha256_file(const std::string& path) {
    std::unique_ptr<FILE, int (*)(FILE*)> f(std::fopen(path.c_str(), "rb"), &std::fclose);
    if (!f) {
        throw std::runtime_error("sha256: cannot open " + path);
    }
    auto ctx = new_ctx();
    std::vector<unsigned char> buf(4 << 20);
    size_t n = 0;
    while ((n = std::fread(buf.data(), 1, buf.size(), f.get())) > 0) {
        if (EVP_DigestUpdate(ctx.get(), buf.data(), n) != 1) {
            throw std::runtime_error("sha256: digest update failed for " + path);
        }
    }
    if (std::ferror(f.get())) {
        throw std::runtime_error("sha256: read error on " + path);
    }
    return finish(ctx.get());
}

std::string sha256_hex(std::string_view data) {
    auto ctx = new_ctx();
    if (EVP_DigestUpdate(ctx.get(), data.data(), data.size()) != 1) {
        throw std::runtime_error("sha256: digest update failed");
    }
    return finish(ctx.get());
}

bool digest_equal(std::string_view a, std::string_view b) {
    if (a.size() != b.size()) return false;
    unsigned char diff = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        diff |= static_cast<unsigned char>(std::tolower(static_cast<unsigned char>(a[i])) ^
                                           std::tolower(static_cast<unsigned char>(b[i])));
    }
    return diff == 0;
}

}  // namespace opca
