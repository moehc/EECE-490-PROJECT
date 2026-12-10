#pragma once
// API keys. The key file stores SHA-256 digests, never the keys themselves, so reading it does not
// reveal a usable credential. One entry per line:
//
//   <sha256-hex-of-key> <client-name> [forward-scope]
//
// `forward-scope` marks a trusted client (the gateway) that may set X-OPCA-Scope to the end user it
// acts for, so the KV cache stays isolated per user behind a shared service key.
// Generate a line with:  opca-keys new <name>  (or opca-inferd --new-key <name>)

#include <string>
#include <string_view>
#include <vector>

namespace opca {

struct ApiKey {
    std::string digest;  // lowercase hex SHA-256 of the key
    std::string name;
    bool forward_scope = false;
};

class KeyStore {
public:
    KeyStore() = default;
    static KeyStore parse(const std::string& text);  // throws std::runtime_error naming the bad line
    static KeyStore load(const std::string& path);   // throws std::runtime_error

    bool enabled() const { return !keys_.empty(); }
    size_t size() const { return keys_.size(); }

    // The entry for a presented key, or nullptr. Every entry is compared in constant time.
    const ApiKey* match(std::string_view presented_key) const;

private:
    std::vector<ApiKey> keys_;
};

// Value of an Authorization header "Bearer <key>", or empty.
std::string_view bearer_token(std::string_view authorization_header);

// A key-file line for `key`.
std::string key_file_line(std::string_view key, std::string_view client_name, bool forward_scope);

// Scope names come from headers; keep them to a safe, bounded alphabet.
bool valid_scope(std::string_view scope);

// Client (user) names in key files: 1-64 characters of [A-Za-z0-9-_.@].
bool valid_client_name(std::string_view name);

// A new random key, "opca_" + 64 hex digits (256 bits from the OpenSSL CSPRNG). Throws on RNG failure.
std::string generate_key();

}  // namespace opca
