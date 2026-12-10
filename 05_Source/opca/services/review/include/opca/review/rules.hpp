#pragma once
// Built-in analyzers that run in-process: tree-sitter rules for C, C++ and Python, and the secret
// scanner. They need no compile database and no external tool, so a review always has them.
//
// Rules (CWE):
//   OPCA-SQLI (89)           a query function (sqlite3_exec, mysql_query, PQexec, execute, query, ...)
//                            receives SQL built by concatenation, formatting (sprintf, std::format,
//                            ostringstream <<, f-strings, %, .format) or a variable built that way
//   OPCA-BUF-GETS (242)      gets()
//   OPCA-BUF-UNBOUNDED (120) strcpy, strcat, sprintf, vsprintf, ... (a literal that fits a known
//                            buffer is not reported)
//   OPCA-BUF-SCANF (120)     scanf-family %s / %[ without a width
//   OPCA-BUF-MEMCPY (787)    memcpy/memmove/strncpy into a fixed array with a size that is neither
//                            sizeof(that array) nor a constant that fits
//   OPCA-PATH-TRAVERSAL (22) fopen/open/ifstream/ofstream/open() on a path built from a constant
//                            directory plus non-constant data, in a function that never canonicalises
//                            or checks the path (realpath, canonical, abspath, "..", ...)
//   OPCA-CMD-INJECTION (78)  system/popen/exec* (and os.system, subprocess with shell=True) with a
//                            non-constant command
//   OPCA-FORMAT-STRING (134) printf-family with a non-constant format
//   OPCA-DESERIALIZATION (502), OPCA-EVAL (95)  Python pickle/marshal/yaml.load, eval/exec
//   OPCA-SECRET (798)        the secret scanner (OPCA-SECRET-ENTROPY for low-confidence strings)
// "Built from" follows the variable's assignments inside the same function (no cross-function flow).

#include "opca/review/finding.hpp"

#include <string>
#include <vector>

namespace opca::review {

struct SourceFile {
    std::string path;     // relative, as given by the client
    std::string content;
};

enum class Lang { C, Cpp, Python, JavaScript, TypeScript, Other };
Lang language_of(const std::string& path);

std::vector<Finding> builtin_scan(const SourceFile& file);
std::vector<Finding> secret_scan(const SourceFile& file);

// The 1-based line `line` of `content` (trimmed, at most 240 characters).
std::string source_line(const std::string& content, int line);

}  // namespace opca::review
