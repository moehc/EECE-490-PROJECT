#pragma once
// Throwaway PKI for TLS/mTLS tests (built on libs/pki): a CA, a server certificate for localhost/127.0.0.1 and a
// client certificate, all generated in memory with OpenSSL and written as PEM files.

#include <string>

namespace opca::testing {

struct TlsFiles {
    std::string ca_cert;
    std::string server_cert;
    std::string server_key;
    std::string client_cert;  // CN = client_cn
    std::string client_key;
};

TlsFiles make_tls_files(const std::string& dir, const std::string& client_cn = "test-client");

}  // namespace opca::testing
