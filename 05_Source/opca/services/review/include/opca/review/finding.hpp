#pragma once
// Normalised findings from every analyzer, and their two output formats: the service's JSON and
// SARIF 2.1.0 (written by our own serializer, so no tool's SARIF quirks leak through).

#include <nlohmann/json.hpp>

#include <string>
#include <vector>

namespace opca::review {

enum class Severity { Info, Low, Medium, High, Critical };
const char* severity_name(Severity s);
bool parse_severity(const std::string& s, Severity& out);
const char* sarif_level(Severity s);       // error / warning / note
double security_severity(Severity s);      // GitHub "security-severity" score

struct Triage {
    bool done = false;
    std::string verdict;     // true_positive, false_positive, uncertain
    std::string severity;    // the model's view
    std::string explanation;
    std::string fix;         // what to change, in words
    std::string patch;       // unified diff; kept only if `git apply --check` accepts it
    std::string error;       // why triage did not happen (timeout, service down)
};

struct Finding {
    std::string rule;                // e.g. "OPCA-SQLI", "clang-tidy/bugprone-...", "cppcheck/bufferAccessOutOfBounds"
    std::vector<std::string> tools;  // every analyzer that reported it
    int cwe = 0;
    Severity severity = Severity::Medium;
    std::string confidence = "medium";  // high, medium, low
    std::string file;
    int line = 0;  // 1-based
    int column = 0;
    int end_line = 0;
    std::string message;
    std::string snippet;  // the source line(s)
    Triage triage;

    std::string fingerprint() const;  // stable id: rule + file + normalised snippet
};

struct RuleInfo {
    std::string id;
    std::string name;
    int cwe = 0;
    Severity severity = Severity::Medium;
    std::string description;
};

// The built-in rules (used for SARIF rule metadata).
const std::vector<RuleInfo>& builtin_rules();
const RuleInfo* find_builtin_rule(const std::string& id);

struct ToolRun {
    std::string name;
    std::string version;
    std::string status;  // ok, skipped, failed, timeout
    std::string detail;
    double ms = 0;
    int findings = 0;
};

struct Report {
    std::string id;
    std::vector<Finding> findings;
    std::vector<ToolRun> tools;
    int files = 0;
    bool truncated = false;  // more findings than review.max_findings
    double ms = 0;
};

nlohmann::json to_json(const Report& r);
nlohmann::json to_sarif(const Report& r);

// Merges findings on the same file and line with the same CWE (or rule), keeping the most severe
// and the union of tools; sorts by severity, then file and line.
std::vector<Finding> merge_findings(std::vector<Finding> in);

}  // namespace opca::review
