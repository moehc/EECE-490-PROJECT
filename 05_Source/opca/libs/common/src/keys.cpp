#include "opca/common/keys.hpp"

#include "opca/common/sha256.hpp"

#include <openssl/rand.h>

#include <algorithm>
#include <cctype>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace opca {
namespace {

bool is_hex64(const std::string& s) {
    return s.size() == 64 && std::all_of(s.begin(), s.end(), [](unsigned char c) { return std::isxdigit(c) != 0; });
}

bool valid_name(std::string_view s) {
    return !s.empty() && s.size() <= 64 && std::all_of(s.begin(), s.end(), [](unsigned char c) {
        return std::isalnum(c) != 0 || c == '-' || c == '_' || c == '.' || c == '@';
    });
}

}  // namespace

KeyStore KeyStore::parse(const std::string& text) {
    KeyStore store;
    std::istringstream in(text);
    std::string line;
    int line_no = 0;
    while (std::getline(in, line)) {
        ++line_no;
        const auto hash = line.find('#');
        if (hash != std::string::npos) line.resize(hash);
        std::istringstream fields(line);
        std::string digest, name, flag, extra;
        if (!(fields >> digest)) continue;  // blank or comment line
        const std::string where = "key file line " + std::to_string(line_no);
        if (!is_hex64(digest)) throw std::runtime_error(where + ": first field must be a 64-digit SHA-256 hex digest");
        if (!(fields >> name) || !valid_name(name)) {
            throw std::runtime_error(where + ": a client name (letters, digits, - _ . @) must follow the digest");
        }
        ApiKey key;
        std::transform(digest.begin(), digest.end(), digest.begin(), [](unsigned char c) { return std::tolower(c); });
        key.digest = digest;
        key.name = name;
        if (fields >> flag) {
            if (flag != "forward-scope") throw std::runtime_error(where + ": unknown flag '" + flag + "'");
            key.forward_scope = true;
        }
        if (fields >> extra) throw std::runtime_error(where + ": unexpected text after the flags");
        for (const auto& k : store.keys_) {
            if (k.digest == key.digest) throw std::runtime_error(where + ": duplicate key");
        }
        store.keys_.push_back(std::move(key));
    }
    return store;
}

KeyStore KeyStore::load(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot read API key file " + path);
    std::stringstream ss;
    ss << in.rdbuf();
    KeyStore store = parse(ss.str());
    if (!store.enabled()) throw std::runtime_error("API key file " + path + " has no keys");
    return store;
}

const ApiKey* KeyStore::match(std::string_view presented_key) const {
    if (presented_key.empty()) return nullptr;
    const std::string digest = sha256_hex(presented_key);
    const ApiKey* found = nullptr;
    for (const auto& k : keys_) {
        if (digest_equal(digest, k.digest) && found == nullptr) found = &k;  // no early exit
    }
    return found;
}

std::string_view bearer_token(std::string_view h) {
    constexpr std::string_view kPrefix = "Bearer ";
    if (h.size() <= kPrefix.size()) return {};
    for (size_t i = 0; i < kPrefix.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(h[i])) != std::tolower(static_cast<unsigned char>(kPrefix[i]))) {
            return {};
        }
    }
    h.remove_prefix(kPrefix.size());
    while (!h.empty() && h.front() == ' ') h.remove_prefix(1);
    while (!h.empty() && (h.back() == ' ' || h.back() == '\r')) h.remove_suffix(1);
    return h;
}

std::string key_file_line(std::string_view key, std::string_view client_name, bool forward_scope) {
    std::string line = sha256_hex(key) + " " + std::string(client_name);
    if (forward_scope) line += " forward-scope";
    return line;
}

bool valid_scope(std::string_view s) {
    return !s.empty() && s.size() <= 128 && std::all_of(s.begin(), s.end(), [](unsigned char c) {
        return std::isalnum(c) != 0 || c == '-' || c == '_' || c == '.' || c == '@' || c == ':';
    });
}

bool valid_client_name(std::string_view name) { return valid_name(name); }

std::string generate_key() {
    unsigned char raw[32];
    if (RAND_bytes(raw, sizeof raw) != 1) throw std::runtime_error("random number generator failure");
    static constexpr char kHex[] = "0123456789abcdef";
    std::string key = "opca_";
    for (unsigned char b : raw) {
        key += kHex[b >> 4];
        key += kHex[b & 0xF];
    }
    return key;
}

}  // namespace opca
