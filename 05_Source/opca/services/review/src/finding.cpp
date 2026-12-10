#include "opca/review/finding.hpp"

#include "opca/common/sha256.hpp"

#include <algorithm>
#include <map>
#include <tuple>

namespace opca::review {

using json = nlohmann::json;

const char* severity_name(Severity s) {
    switch (s) {
        case Severity::Info: return "info";
        case Severity::Low: return "low";
        case Severity::Medium: return "medium";
        case Severity::High: return "high";
        case Severity::Critical: return "critical";
    }
    return "medium";
}

bool parse_severity(const std::string& s, Severity& out) {
    if (s == "info") out = Severity::Info;
    else if (s == "low") out = Severity::Low;
    else if (s == "medium") out = Severity::Medium;
    else if (s == "high") out = Severity::High;
    else if (s == "critical") out = Severity::Critical;
    else return false;
    return true;
}

const char* sarif_level(Severity s) {
    if (s >= Severity::High) return "error";
    if (s == Severity::Medium) return "warning";
    return "note";
}

double security_severity(Severity s) {
    switch (s) {
        case Severity::Critical: return 9.5;
        case Severity::High: return 8.0;
        case Severity::Medium: return 5.5;
        case Severity::Low: return 3.0;
        case Severity::Info: return 0.0;
    }
    return 5.5;
}

std::string Finding::fingerprint() const {
    std::string norm;
    for (char c : snippet) {
        if (c != ' ' && c != '\t' && c != '\n' && c != '\r') norm += c;
    }
    return sha256_hex(rule + "\n" + file + "\n" + norm).substr(0, 32);
}

const std::vector<RuleInfo>& builtin_rules() {
    static const std::vector<RuleInfo> rules = {
        {"OPCA-SQLI", "sql-injection", 89, Severity::High,
         "SQL built from strings that include non-constant data and passed to a query function. Use a prepared statement with bound parameters."},
        {"OPCA-BUF-GETS", "gets", 242, Severity::Critical, "gets() cannot limit the input size. Use fgets() with the buffer size."},
        {"OPCA-BUF-UNBOUNDED", "unbounded-copy", 120, Severity::High,
         "An unbounded string copy or format (strcpy, strcat, sprintf, ...) can write past the destination buffer. Use a bounded "
         "function with the destination size, or std::string."},
        {"OPCA-BUF-SCANF", "scanf-unbounded-string", 120, Severity::High,
         "%s or %[ without a field width reads any length into a fixed buffer. Give a width one less than the buffer size."},
        {"OPCA-BUF-MEMCPY", "copy-size-not-from-destination", 787, Severity::Medium,
         "The size of a copy into a fixed-size array does not come from the array; a larger value overflows it."},
        {"OPCA-PATH-TRAVERSAL", "path-traversal", 22, Severity::High,
         "A file path is built from non-constant data and opened without canonicalising it and checking it stays inside the "
         "intended directory, so \"../\" sequences can reach other files."},
        {"OPCA-CMD-INJECTION", "command-injection", 78, Severity::High,
         "A shell command is built from non-constant data. Use an exec-style API with an argument vector, or validate the input."},
        {"OPCA-FORMAT-STRING", "format-string", 134, Severity::Medium, "The format string is not a constant."},
        {"OPCA-SECRET", "hardcoded-secret", 798, Severity::High,
         "A credential is written in the source. Load it from the environment or a secret store, and rotate it."},
        {"OPCA-SECRET-ENTROPY", "possible-secret", 798, Severity::Low, "A long random-looking string may be a credential."},
        {"OPCA-DESERIALIZATION", "unsafe-deserialization", 502, Severity::High,
         "Deserialising untrusted data with pickle/marshal/yaml.load can run arbitrary code."},
        {"OPCA-EVAL", "eval", 95, Severity::High, "eval/exec of non-constant data runs arbitrary code."},
    };
    return rules;
}

const RuleInfo* find_builtin_rule(const std::string& id) {
    for (const auto& r : builtin_rules()) {
        if (r.id == id) return &r;
    }
    return nullptr;
}

std::vector<Finding> merge_findings(std::vector<Finding> in) {
    std::map<std::tuple<std::string, int, std::string>, size_t> at;
    std::vector<Finding> out;
    for (auto& f : in) {
        const std::string key = f.cwe ? "cwe" + std::to_string(f.cwe) : f.rule;
        const auto k = std::make_tuple(f.file, f.line, key);
        const auto it = at.find(k);
        if (it == at.end()) {
            at.emplace(k, out.size());
            out.push_back(std::move(f));
            continue;
        }
        Finding& m = out[it->second];
        for (const auto& t : f.tools) {
            if (std::find(m.tools.begin(), m.tools.end(), t) == m.tools.end()) m.tools.push_back(t);
        }
        // Keep the built-in rule's wording when it is one of the reporters; otherwise the more severe.
        const bool f_builtin = f.rule.rfind("OPCA-", 0) == 0;
        const bool m_builtin = m.rule.rfind("OPCA-", 0) == 0;
        if ((f_builtin && !m_builtin) || (f_builtin == m_builtin && f.severity > m.severity)) {
            auto tools = std::move(m.tools);
            m = std::move(f);
            m.tools = std::move(tools);
        }
        if (m.tools.size() > 1 && m.confidence != "high") m.confidence = "high";  // two tools agree
    }
    std::sort(out.begin(), out.end(), [](const Finding& a, const Finding& b) {
        if (a.severity != b.severity) return a.severity > b.severity;
        return std::tie(a.file, a.line, a.rule) < std::tie(b.file, b.line, b.rule);
    });
    return out;
}

namespace {

json triage_json(const Triage& t) {
    json j = {{"done", t.done}};
    if (t.done) {
        j["verdict"] = t.verdict;
        j["severity"] = t.severity;
        j["explanation"] = t.explanation;
        j["fix"] = t.fix;
        j["patch"] = t.patch.empty() ? json(nullptr) : json(t.patch);
    } else if (!t.error.empty()) {
        j["error"] = t.error;
    }
    return j;
}

}  // namespace

json to_json(const Report& r) {
    json findings = json::array();
    for (const auto& f : r.findings) {
        json j = {{"id", f.fingerprint()},
                  {"rule", f.rule},
                  {"tools", f.tools},
                  {"cwe", f.cwe ? json("CWE-" + std::to_string(f.cwe)) : json(nullptr)},
                  {"severity", severity_name(f.severity)},
                  {"confidence", f.confidence},
                  {"file", f.file},
                  {"line", f.line},
                  {"column", f.column},
                  {"end_line", f.end_line ? f.end_line : f.line},
                  {"message", f.message},
                  {"snippet", f.snippet},
                  {"triage", triage_json(f.triage)}};
        findings.push_back(std::move(j));
    }
    json tools = json::array();
    for (const auto& t : r.tools) {
        tools.push_back({{"name", t.name}, {"version", t.version}, {"status", t.status}, {"detail", t.detail},
                         {"ms", t.ms}, {"findings", t.findings}});
    }
    std::map<std::string, int> by_sev;
    for (const auto& f : r.findings) ++by_sev[severity_name(f.severity)];
    return {{"id", r.id},
            {"object", "review"},
            {"findings", findings},
            {"summary", {{"files", r.files}, {"findings", r.findings.size()}, {"by_severity", by_sev}, {"truncated", r.truncated},
                         {"ms", r.ms}}},
            {"tools", tools}};
}

json to_sarif(const Report& r) {
    // Rules: one entry per rule id used, built-in ones with full metadata.
    json rules = json::array();
    std::map<std::string, int> rule_index;
    auto rule_for = [&](const Finding& f) {
        const auto it = rule_index.find(f.rule);
        if (it != rule_index.end()) return it->second;
        json rule = {{"id", f.rule}};
        json tags = json::array({"security"});
        if (f.cwe) tags.push_back("external/cwe/cwe-" + std::to_string(f.cwe));
        if (const RuleInfo* b = find_builtin_rule(f.rule)) {
            rule["name"] = b->name;
            rule["shortDescription"] = {{"text", b->name}};
            rule["fullDescription"] = {{"text", b->description}};
            rule["help"] = {{"text", b->description}};
            rule["defaultConfiguration"] = {{"level", sarif_level(b->severity)}};
            rule["properties"] = {{"tags", tags}, {"security-severity", std::to_string(security_severity(b->severity)).substr(0, 3)},
                                  {"precision", "medium"}};
        } else {
            rule["shortDescription"] = {{"text", f.rule}};
            rule["properties"] = {{"tags", tags}};
        }
        const int idx = static_cast<int>(rules.size());
        rules.push_back(std::move(rule));
        rule_index.emplace(f.rule, idx);
        return idx;
    };
    json results = json::array();
    for (const auto& f : r.findings) {
        const int idx = rule_for(f);
        json region = {{"startLine", std::max(1, f.line)}};
        if (f.column > 0) region["startColumn"] = f.column;
        if (f.end_line >= f.line && f.end_line > 0) region["endLine"] = f.end_line;
        if (!f.snippet.empty()) region["snippet"] = {{"text", f.snippet}};
        json props = {{"tools", f.tools}, {"confidence", f.confidence}, {"severity", severity_name(f.severity)},
                      {"security-severity", std::to_string(security_severity(f.severity)).substr(0, 3)}};
        if (f.cwe) props["cwe"] = "CWE-" + std::to_string(f.cwe);
        if (f.triage.done) {
            props["triage"] = {{"verdict", f.triage.verdict}, {"severity", f.triage.severity}, {"explanation", f.triage.explanation},
                               {"fix", f.triage.fix}};
            if (!f.triage.patch.empty()) props["patch"] = f.triage.patch;
        }
        std::string text = f.message;
        if (f.triage.done && !f.triage.explanation.empty()) text += "\n\n" + f.triage.explanation;
        results.push_back({{"ruleId", f.rule},
                           {"ruleIndex", idx},
                           {"level", sarif_level(f.severity)},
                           {"message", {{"text", text}}},
                           {"locations", json::array({{{"physicalLocation",
                                                        {{"artifactLocation", {{"uri", f.file}, {"uriBaseId", "SRCROOT"}}},
                                                         {"region", region}}}}})},
                           {"partialFingerprints", {{"primaryLocationLineHash", f.fingerprint()}}},
                           {"properties", props}});
    }
    json notifications = json::array();
    for (const auto& t : r.tools) {
        if (t.status == "ok") continue;
        notifications.push_back({{"level", t.status == "skipped" ? "note" : "warning"},
                                 {"message", {{"text", t.name + ": " + t.status + (t.detail.empty() ? "" : " (" + t.detail + ")")}}}});
    }
    json run = {{"tool", {{"driver", {{"name", "opca-review"}, {"version", OPCA_VERSION}, {"semanticVersion", OPCA_VERSION}, {"rules", rules}}}}},
                {"originalUriBaseIds", {{"SRCROOT", {{"description", {{"text", "The root of the reviewed files"}}}}}}},
                {"results", results},
                {"invocations", json::array({{{"executionSuccessful", true}, {"toolExecutionNotifications", notifications}}})},
                {"columnKind", "utf16CodeUnits"},
                {"properties", {{"review_id", r.id}, {"truncated", r.truncated}}}};
    return {{"$schema", "https://json.schemastore.org/sarif-2.1.0.json"}, {"version", "2.1.0"}, {"runs", json::array({run})}};
}

}  // namespace opca::review
