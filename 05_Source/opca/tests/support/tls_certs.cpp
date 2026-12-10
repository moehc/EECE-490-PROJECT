#include "tls_certs.hpp"

#include "opca/pki/pki.hpp"

namespace opca::testing {

TlsFiles make_tls_files(const std::string& dir, const std::string& client_cn) {
    TlsFiles t;
    t.ca_cert = dir + "/ca.pem";
    t.server_cert = dir + "/server.pem";
    t.server_key = dir + "/server-key.pem";
    t.client_cert = dir + "/client.pem";
    t.client_key = dir + "/client-key.pem";

    const pki::Pem ca = pki::make_ca("opca test CA", 1);
    const pki::Pem server = pki::issue(ca, "localhost", pki::Usage::Server, {"DNS:localhost", "IP:127.0.0.1"}, 1);
    const pki::Pem client = pki::issue(ca, client_cn, pki::Usage::Client, {}, 1);
    pki::write_file(t.ca_cert, ca.cert, false);
    pki::write_file(t.server_cert, server.cert, false);
    pki::write_file(t.server_key, server.key, true);
    pki::write_file(t.client_cert, client.cert, false);
    pki::write_file(t.client_key, client.key, true);
    return t;
}

}  // namespace opca::testing
