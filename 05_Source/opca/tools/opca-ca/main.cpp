// opca-ca: a private certificate authority for the deployment (no external CA, no network).
//   opca-ca init   --dir <dir> [--cn <name>] [--days N]                       CA certificate and key
//   opca-ca server --dir <dir> --name <file-stem> --san DNS:host|IP:addr ... server certificate
//   opca-ca client --dir <dir> --name <user> [--days N]                      developer certificate (CN = user)
// Keys are EC P-256, written 0600; certificates 0644. The CA key never needs to leave the admin host.

#include "opca/common/keys.hpp"
#include "opca/pki/pki.hpp"

#include <sys/stat.h>

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace {

void usage() {
    std::fputs(
        "usage:\n"
        "  opca-ca init   --dir <dir> [--cn <name>] [--days 3650]\n"
        "  opca-ca server --dir <dir> --name <stem> --san DNS:<host> [--san IP:<addr>]... [--days 825]\n"
        "  opca-ca client --dir <dir> --name <user> [--days 365]\n"
        "files: <dir>/ca.pem, ca-key.pem; <dir>/<stem>.pem, <stem>-key.pem\n",
        stderr);
}

struct Args {
    std::string command, dir, name, cn = "OPCA private CA";
    std::vector<std::string> sans;
    int days = 0;
};

bool parse(int argc, char** argv, Args& a) {
    if (argc < 2) return false;
    a.command = argv[1];
    for (int i = 2; i < argc; ++i) {
        const std::string s = argv[i];
        if (i + 1 >= argc) return false;
        const std::string v = argv[++i];
        if (s == "--dir") a.dir = v;
        else if (s == "--name") a.name = v;
        else if (s == "--cn") a.cn = v;
        else if (s == "--san") a.sans.push_back(v);
        else if (s == "--days") {
            if (v.empty() || v.find_first_not_of("0123456789") != std::string::npos || v.size() > 5) return false;
            a.days = std::stoi(v);
        } else return false;
    }
    return !a.dir.empty();
}

bool exists(const std::string& p) { return std::filesystem::exists(p); }

}  // namespace

int main(int argc, char** argv) {
    Args a;
    if (!parse(argc, argv, a)) {
        usage();
        return 2;
    }
    using namespace opca::pki;
    try {
        const std::string ca_cert = a.dir + "/ca.pem";
        const std::string ca_key = a.dir + "/ca-key.pem";
        if (a.command == "init") {
            std::filesystem::create_directories(a.dir);
            if (exists(ca_cert) || exists(ca_key)) {
                std::fprintf(stderr, "%s already has a CA; refusing to overwrite it\n", a.dir.c_str());
                return 1;
            }
            const Pem ca = make_ca(a.cn, a.days > 0 ? a.days : 3650);
            write_file(ca_key, ca.key, true);
            write_file(ca_cert, ca.cert, false);
            std::printf("CA created: %s (distribute) and %s (keep offline)\n", ca_cert.c_str(), ca_key.c_str());
            return 0;
        }
        if (a.command != "server" && a.command != "client") {
            usage();
            return 2;
        }
        if (a.name.empty()) {
            usage();
            return 2;
        }
        if (!opca::valid_client_name(a.name)) {
            std::fprintf(stderr, "--name must be 1-64 characters of [A-Za-z0-9-_.@]\n");
            return 2;
        }
        const Pem ca{read_file(ca_cert), read_file(ca_key)};
        const std::string cert_path = a.dir + "/" + a.name + ".pem";
        const std::string key_path = a.dir + "/" + a.name + "-key.pem";
        if (exists(cert_path) || exists(key_path)) {
            std::fprintf(stderr, "%s already exists; remove it first to re-issue\n", cert_path.c_str());
            return 1;
        }
        Pem issued;
        if (a.command == "server") {
            if (a.sans.empty()) {
                std::fputs("a server certificate needs at least one --san DNS:<host> or IP:<addr>\n", stderr);
                return 2;
            }
            issued = issue(ca, a.sans.front().substr(a.sans.front().find(':') + 1), Usage::Server, a.sans,
                           a.days > 0 ? a.days : 825);
        } else {
            issued = issue(ca, a.name, Usage::Client, {}, a.days > 0 ? a.days : 365);
        }
        write_file(key_path, issued.key, true);
        write_file(cert_path, issued.cert, false);
        std::printf("%s certificate for %s: %s, key %s\n", a.command.c_str(), subject_cn(issued.cert).c_str(),
                    cert_path.c_str(), key_path.c_str());
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "opca-ca: %s\n", e.what());
        return 1;
    }
}
