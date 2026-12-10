#pragma once
// External analyzers, each run as a confined child process (opca::proc: no network, time, CPU and
// memory limits, own process group) in the job's directory, their output normalised to Findings.
//   clang-tidy   C/C++ (clang-analyzer security/core/unix checks, bugprone, cert); no compile
//                database: each file is analysed with -std and the job directory on the include path
//   cppcheck     C/C++, --enable=warning,portability --inconclusive; CWE ids come from cppcheck
//   semgrep      optional (off by default: it is Python), local rules only, --metrics=off

#include "opca/review/config.hpp"
#include "opca/review/finding.hpp"

#include <string>
#include <vector>

namespace opca::review {

struct AnalyzerOutput {
    ToolRun run;
    std::vector<Finding> findings;
};

// `files` are relative to `dir`.
AnalyzerOutput run_clang_tidy(const Config::Analyzers& cfg, const std::string& dir, const std::vector<std::string>& files);
AnalyzerOutput run_cppcheck(const Config::Analyzers& cfg, const std::string& dir, const std::vector<std::string>& files);
AnalyzerOutput run_semgrep(const Config::Analyzers& cfg, const std::string& dir, const std::vector<std::string>& files);

// Output parsers (exposed for tests).
std::vector<Finding> parse_clang_tidy(const std::string& output, const std::string& dir);
std::vector<Finding> parse_cppcheck(const std::string& output, const std::string& dir);
std::vector<Finding> parse_semgrep(const std::string& output, const std::string& dir);

// CWE for a clang-tidy check name (0 if none is known).
int clang_tidy_cwe(const std::string& check);

}  // namespace opca::review
