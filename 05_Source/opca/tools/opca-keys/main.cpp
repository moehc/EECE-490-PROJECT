// opca-keys: manage API key files (the gateway's user keys and the services' client keys).
// Files hold SHA-256 digests only; a key is shown once, when it is created.

#include "opca/common/keys.hpp"

#include <sys/stat.h>
#include <unistd.h>

#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

void usage() {
    std::fputs(
        "usage:\n"
        "  opca-keys new <name> [--forward-scope] [--file <keys>]   create a key; prints it once and appends its\n"
        "                                                           line to <keys> (or prints the line)\n"
        "  opca-keys hash <name> [--forward-scope]                  key-file line for a key read from stdin\n"
        "  opca-keys list --file <keys>                             names and digest prefixes\n"
        "  opca-keys revoke <name> --file <keys>                    remove every key of <name>; then send SIGHUP\n"
        "                                                           to opca-gatewayd (or restart the service)\n"
        "names: 1-64 characters of [A-Za-z0-9-_.@]. --forward-scope marks a trusted service client\n"
        "(the gateway) that may name the end user in X-OPCA-Scope; never give it to developers.\n",
        stderr);
}

std::string read_all(const std::string& path) {
    std::ifstream in(path);
    if (!in) return {};
    std::stringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

// Writes via a temporary file and rename so a crash never leaves a half-written key file.
void write_atomically(const std::string& path, const std::string& content) {
    const std::string tmp = path + ".tmp";
    {
        std::ofstream out(tmp, std::ios::trunc);
        if (!out) throw std::runtime_error("cannot write " + tmp);
        out << content;
        if (!out.flush()) throw std::runtime_error("cannot write " + tmp);
    }
    ::chmod(tmp.c_str(), 0640);
    if (std::rename(tmp.c_str(), path.c_str()) != 0) throw std::runtime_error("cannot replace " + path);
}

struct Args {
    std::string command;
    std::string name;
    std::string file;
    bool forward = false;
};

bool parse(int argc, char** argv, Args& a) {
    if (argc < 2) return false;
    a.command = argv[1];
    for (int i = 2; i < argc; ++i) {
        const std::string s = argv[i];
        if (s == "--forward-scope") a.forward = true;
        else if (s == "--file" && i + 1 < argc) a.file = argv[++i];
        else if (!s.empty() && s[0] != '-' && a.name.empty()) a.name = s;
        else return false;
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    Args a;
    if (!parse(argc, argv, a)) {
        usage();
        return 2;
    }
    try {
        if (a.command == "new" || a.command == "hash") {
            if (!opca::valid_client_name(a.name)) {
                std::fprintf(stderr, "invalid name '%s': use 1-64 characters of [A-Za-z0-9-_.@]\n", a.name.c_str());
                return 2;
            }
            std::string key;
            if (a.command == "new") {
                key = opca::generate_key();
            } else if (!std::getline(std::cin, key) || key.empty()) {
                std::fputs("expected the key on stdin\n", stderr);
                return 2;
            }
            const std::string line = opca::key_file_line(key, a.name, a.forward);
            if (!a.file.empty()) {
                std::string text = read_all(a.file);
                const auto existing = opca::KeyStore::parse(text);  // refuse to append to a broken file
                if (existing.match(key)) {
                    std::fputs("that key is already in the file\n", stderr);
                    return 1;
                }
                if (!text.empty() && text.back() != '\n') text += '\n';
                write_atomically(a.file, text + line + "\n");
                std::fprintf(stderr, "added %s to %s\n", a.name.c_str(), a.file.c_str());
            } else {
                std::printf("%s\n", line.c_str());
            }
            if (a.command == "new") std::printf("key for %s (shown once): %s\n", a.name.c_str(), key.c_str());
            return 0;
        }
        if (a.command == "list") {
            if (a.file.empty()) {
                usage();
                return 2;
            }
            const std::string text = read_all(a.file);
            opca::KeyStore::parse(text);  // validates
            std::istringstream in(text);
            std::string line;
            while (std::getline(in, line)) {
                const auto hash = line.find('#');
                if (hash != std::string::npos) line.resize(hash);
                std::istringstream f(line);
                std::string digest, name, flag;
                if (!(f >> digest >> name)) continue;
                f >> flag;
                std::printf("%-32s %s…%s\n", name.c_str(), digest.substr(0, 12).c_str(),
                            flag.empty() ? "" : ("  " + flag).c_str());
            }
            return 0;
        }
        if (a.command == "revoke") {
            if (a.file.empty() || a.name.empty()) {
                usage();
                return 2;
            }
            const std::string text = read_all(a.file);
            opca::KeyStore::parse(text);
            std::istringstream in(text);
            std::string line, out;
            int removed = 0;
            while (std::getline(in, line)) {
                std::string body = line;
                const auto hash = body.find('#');
                if (hash != std::string::npos) body.resize(hash);
                std::istringstream f(body);
                std::string digest, name;
                if ((f >> digest >> name) && name == a.name) {
                    ++removed;
                    continue;
                }
                out += line + "\n";
            }
            if (removed == 0) {
                std::fprintf(stderr, "no key named %s in %s\n", a.name.c_str(), a.file.c_str());
                return 1;
            }
            write_atomically(a.file, out);
            std::printf("revoked %d key(s) of %s; reload the gateway (SIGHUP) for it to take effect\n", removed, a.name.c_str());
            return 0;
        }
        usage();
        return 2;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "opca-keys: %s\n", e.what());
        return 1;
    }
}
