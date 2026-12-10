// opca-redact: replaces secrets in text with <redacted:RULE>, using the same scanner as the context
// engine and the review service. Used to clean code before it becomes fine-tuning data (M7).
//
//   opca-redact [--keep-lines] < in > out     redacted text on stdout; "<n> secret(s) redacted" on stderr
//   opca-redact --check FILE...               lists file:line:rule for every finding (never the value);
//                                             exit 1 if any file has one
// Exit status: 0 = done (or nothing found with --check), 1 = --check found secrets, 2 = usage or I/O error.

#include "opca/secrets/secrets.hpp"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <sstream>
#include <string>
#include <vector>

namespace {

void usage() {
    std::fputs(
        "usage:\n"
        "  opca-redact [--keep-lines] < in > out   replace secrets with <redacted:RULE>\n"
        "  opca-redact --check FILE...             list file:line:rule of each secret; exit 1 if any\n"
        "--keep-lines keeps the newlines of a redacted multi-line secret (private keys), so line\n"
        "numbers after it do not move.\n",
        stderr);
}

bool read_file(const std::string& path, std::string& out) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    out.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    return !in.bad();
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<std::string> args(argv + 1, argv + argc);
    if (!args.empty() && (args[0] == "-h" || args[0] == "--help")) {
        usage();
        return 0;
    }
    if (!args.empty() && args[0] == "--check") {
        if (args.size() < 2) {
            usage();
            return 2;
        }
        int found = 0;
        for (size_t i = 1; i < args.size(); ++i) {
            std::string text;
            if (!read_file(args[i], text)) {
                std::fprintf(stderr, "opca-redact: cannot read %s\n", args[i].c_str());
                return 2;
            }
            for (const auto& f : opca::secrets::scan(text)) {
                std::printf("%s:%d:%s%s\n", args[i].c_str(), f.line, f.rule.c_str(), f.high_confidence ? "" : " (low confidence)");
                ++found;
            }
        }
        return found > 0 ? 1 : 0;
    }
    bool keep_lines = false;
    for (const auto& a : args) {
        if (a == "--keep-lines") {
            keep_lines = true;
        } else {
            usage();
            return 2;
        }
    }
    std::ios::sync_with_stdio(false);
    std::string text((std::istreambuf_iterator<char>(std::cin)), std::istreambuf_iterator<char>());
    if (std::cin.bad()) {
        std::fputs("opca-redact: cannot read stdin\n", stderr);
        return 2;
    }
    size_t count = 0;
    const std::string out = opca::secrets::redact_all(text, &count, keep_lines);
    std::cout.write(out.data(), static_cast<std::streamsize>(out.size()));
    std::cout.flush();
    if (!std::cout) return 2;
    if (count > 0) std::fprintf(stderr, "%zu secret(s) redacted\n", count);
    return 0;
}
