#pragma once
// Install-time private PKI for TLS and mTLS between IDEs, the gateway and the services: a CA,
// server certificates (with DNS/IP subject alternative names) and per-user client certificates.
// EC P-256 keys, SHA-256 signatures, OpenSSL 3.

#include <string>
#include <vector>

namespace opca::pki {

struct Pem {
    std::string cert;
    std::string key;
};

enum class Usage { Server, Client };

// Self-signed CA certificate and key.
Pem make_ca(const std::string& common_name, int days);

// Certificate signed by `ca`. Server certificates need at least one SAN ("DNS:host" or "IP:addr").
Pem issue(const Pem& ca, const std::string& common_name, Usage usage, const std::vector<std::string>& sans, int days);

// Subject common name of a PEM certificate (empty if unreadable).
std::string subject_cn(const std::string& cert_pem);

// Writes a file readable only by its owner (keys) or by everyone (certificates).
void write_file(const std::string& path, const std::string& content, bool private_key);
std::string read_file(const std::string& path);

}  // namespace opca::pki
