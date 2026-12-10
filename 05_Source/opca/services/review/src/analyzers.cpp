#include "opca/review/analyzers.hpp"

#include "opca/common/process.hpp"
#include "opca/review/rules.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <map>
#include <mutex>
#include <regex>
#include <set>
#include <sstream>

namespace opca::review {

namespace {

using json = nlohmann::json;

std::string relative_to(const std::string& path, const std::string& dir) {
    if (path.rfind(dir + "/", 0) == 0) return path.substr(dir.size() + 1);
    if (path.rfind("./", 0) == 0) return path.substr(2);
    return path;
}

proc::Options options(const Config::Analyzers& cfg, const std::string& dir) {
    proc::Options o;
    o.cwd = dir;
    o.timeout_ms = cfg.timeout_s * 1000;
    o.cpu_seconds = cfg.cpu_s;
    o.memory_bytes = cfg.memory_mb << 20;
    o.file_bytes = 256u << 20;
    o.no_network = true;
    o.env = {"PATH=/usr/bin:/bin", "HOME=/nonexistent", "LC_ALL=C", "SEMGREP_SEND_METRICS=off", "SEMGREP_ENABLE_VERSION_CHECK=0",
             "XDG_CACHE_HOME=" + dir + "/.cache"};
    return o;
}

std::string version_of(const std::string& binary, const std::string& flag, const std::string& marker) {
    static std::mutex m;
    static std::map<std::string, std::string> cache;
    std::lock_guard lock(m);
    const auto it = cache.find(binary);
    if (it != cache.end()) return it->second;
    std::string v;
    try {
        proc::Options o;
        o.timeout_ms = 10000;
        const auto r = proc::run({binary, flag}, o);
        const std::string all = r.out + r.err;
        const auto p = all.find(marker);
        if (p != std::string::npos) {
            v = all.substr(p + marker.size());
            v = v.substr(0, v.find_first_of(" \n\r"));
        }
    } catch (const std::exception&) {
    }
    cache[binary] = v;
    return v;
}

bool is_c(const std::string& f) { return language_of(f) == Lang::C; }
bool is_cxx(const std::string& f) { return language_of(f) == Lang::Cpp; }

void finish(AnalyzerOutput& out, const proc::Result& r, const char* what) {
    out.run.ms += r.ms;
    if (r.timed_out) {
        out.run.status = "timeout";
        out.run.detail = what;
    }
}

Severity clang_tidy_severity(const std::string& check, const std::string& level) {
    if (check.rfind("clang-analyzer-security", 0) == 0) return Severity::High;
    if (check.rfind("clang-analyzer-", 0) == 0) return Severity::Medium;
    if (check.rfind("cert-", 0) == 0) return Severity::Medium;
    if (level == "error") return Severity::High;
    return Severity::Low;
}

}  // namespace

int clang_tidy_cwe(const std::string& c) {
    static const std::map<std::string, int> exact = {
        {"clang-analyzer-security.insecureAPI.strcpy", 120},
        {"clang-analyzer-security.insecureAPI.gets", 242},
        {"clang-analyzer-security.insecureAPI.DeprecatedOrUnsafeBufferHandling", 120},
        {"clang-analyzer-security.insecureAPI.rand", 338},
        {"clang-analyzer-security.insecureAPI.mktemp", 377},
        {"clang-analyzer-security.insecureAPI.vfork", 676},
        {"clang-analyzer-security.FloatLoopCounter", 1339},
        {"clang-analyzer-security.ArrayBound", 787},
        {"clang-analyzer-core.NullDereference", 476},
        {"clang-analyzer-core.DivideZero", 369},
        {"clang-analyzer-core.uninitialized.Assign", 457},
        {"clang-analyzer-core.CallAndMessage", 476},
        {"clang-analyzer-unix.Malloc", 401},
        {"clang-analyzer-unix.MismatchedDeallocator", 762},
        {"clang-analyzer-cplusplus.NewDelete", 416},
        {"clang-analyzer-cplusplus.NewDeleteLeaks", 401},
        {"cert-env33-c", 78},
        {"cert-err34-c", 754},
        {"cert-msc30-c", 338},
        {"cert-msc50-cpp", 338},
        {"cert-msc32-c", 335},
        {"cert-msc51-cpp", 335},
        {"cert-str34-c", 704},
        {"bugprone-not-null-terminated-result", 170},
        {"bugprone-signed-char-misuse", 704},
        {"bugprone-use-after-move", 416},
        {"bugprone-unsafe-functions", 676},
    };
    const auto it = exact.find(c);
    return it == exact.end() ? 0 : it->second;
}

std::vector<Finding> parse_clang_tidy(const std::string& output, const std::string& dir) {
    static const std::regex line_re(R"(^(.+?):(\d+):(\d+): (warning|error): (.*) \[([^\]]+)\]$)");
    std::vector<Finding> out;
    std::istringstream in(output);
    std::string line;
    while (std::getline(in, line)) {
        std::smatch m;
        if (!std::regex_match(line, m, line_re)) continue;
        std::string check = m[6];
        if (const auto comma = check.find(','); comma != std::string::npos) check.resize(comma);  // "a,-warnings-as-errors"
        if (check.rfind("clang-diagnostic-", 0) == 0) continue;  // compiler errors: missing headers without a build
        Finding f;
        f.rule = "clang-tidy/" + check;
        f.tools = {"clang-tidy"};
        f.cwe = clang_tidy_cwe(check);
        f.severity = clang_tidy_severity(check, m[4]);
        f.confidence = check.rfind("clang-analyzer-", 0) == 0 ? "high" : "medium";
        f.file = relative_to(m[1], dir);
        f.line = std::stoi(m[2]);
        f.column = std::stoi(m[3]);
        f.end_line = f.line;
        f.message = m[5];
        out.push_back(std::move(f));
    }
    return out;
}

std::vector<Finding> parse_cppcheck(const std::string& output, const std::string& dir) {
    // --template={file}|~|{line}|~|{column}|~|{severity}|~|{id}|~|{cwe}|~|{message}
    static const std::set<std::string> skip = {"missingInclude", "missingIncludeSystem", "unmatchedSuppression", "checkersReport",
                                               "normalCheckLevelMaxBranches", "toomanyconfigs", "syntaxError", "internalAstError",
                                               "unknownMacro", "noValidConfiguration", "preprocessorErrorDirective"};
    std::vector<Finding> out;
    std::istringstream in(output);
    std::string line;
    while (std::getline(in, line)) {
        std::vector<std::string> parts;
        size_t pos = 0;
        while (true) {
            const size_t sep = line.find("|~|", pos);
            parts.push_back(line.substr(pos, sep == std::string::npos ? std::string::npos : sep - pos));
            if (sep == std::string::npos) break;
            pos = sep + 3;
        }
        if (parts.size() != 7 || skip.count(parts[4])) continue;
        Finding f;
        f.rule = "cppcheck/" + parts[4];
        f.tools = {"cppcheck"};
        try {
            f.line = std::stoi(parts[1]);
            f.column = std::stoi(parts[2]);
            f.cwe = std::stoi(parts[5]);
        } catch (const std::exception&) {
            continue;
        }
        const std::string& sev = parts[3];
        f.severity = sev == "error" ? Severity::High : sev == "warning" ? Severity::Medium : Severity::Low;
        f.confidence = sev == "error" ? "high" : "medium";
        if (line.find("inconclusive") != std::string::npos) f.confidence = "low";
        f.file = relative_to(parts[0], dir);
        f.end_line = f.line;
        f.message = parts[6];
        out.push_back(std::move(f));
    }
    return out;
}

std::vector<Finding> parse_semgrep(const std::string& output, const std::string& dir) {
    std::vector<Finding> out;
    json j;
    try {
        j = json::parse(output);
    } catch (const json::exception&) {
        return out;
    }
    for (const auto& r : j.value("results", json::array())) {
        Finding f;
        f.rule = "semgrep/" + r.value("check_id", std::string("unknown"));
        f.tools = {"semgrep"};
        f.file = relative_to(r.value("path", std::string()), dir);
        f.line = r.value("start", json::object()).value("line", 0);
        f.column = r.value("start", json::object()).value("col", 0);
        f.end_line = r.value("end", json::object()).value("line", f.line);
        const auto extra = r.value("extra", json::object());
        f.message = extra.value("message", std::string());
        const std::string sev = extra.value("severity", std::string("WARNING"));
        f.severity = sev == "ERROR" ? Severity::High : sev == "WARNING" ? Severity::Medium : Severity::Low;
        f.confidence = extra.value("metadata", json::object()).value("confidence", std::string("MEDIUM")) == "HIGH" ? "high" : "medium";
        const auto cwe = extra.value("metadata", json::object()).value("cwe", json());
        std::string c = cwe.is_array() && !cwe.empty() && cwe[0].is_string() ? cwe[0].get<std::string>() : cwe.is_string() ? cwe.get<std::string>() : "";
        if (c.rfind("CWE-", 0) == 0) {
            try {
                f.cwe = std::stoi(c.substr(4));
            } catch (const std::exception&) {
            }
        }
        out.push_back(std::move(f));
    }
    return out;
}

AnalyzerOutput run_clang_tidy(const Config::Analyzers& cfg, const std::string& dir, const std::vector<std::string>& files) {
    AnalyzerOutput out;
    out.run.name = "clang-tidy";
    out.run.status = "ok";
    if (cfg.clang_tidy.empty()) {
        out.run.status = "skipped";
        out.run.detail = "disabled";
        return out;
    }
    out.run.version = version_of(cfg.clang_tidy, "--version", "LLVM version ");
    if (out.run.version.empty()) {
        out.run.status = "skipped";
        out.run.detail = cfg.clang_tidy + " not found";
        return out;
    }
    if (std::none_of(files.begin(), files.end(), [](const std::string& f) { return is_c(f) || is_cxx(f); })) {
        out.run.status = "skipped";
        out.run.detail = "no C or C++ files";
        return out;
    }
    for (const bool c : {true, false}) {
        std::vector<std::string> group;
        for (const auto& f : files) {
            if (c ? is_c(f) : is_cxx(f)) group.push_back(f);
        }
        if (group.empty()) continue;
        std::vector<std::string> argv = {cfg.clang_tidy, "--quiet", "--checks=" + cfg.clang_tidy_checks, "--header-filter=.*"};
        argv.insert(argv.end(), group.begin(), group.end());
        argv.push_back("--");
        argv.push_back(c ? "-std=c11" : "-std=" + cfg.cxx_std);
        if (!c) argv.push_back("-xc++");
        argv.push_back("-I" + dir);
        argv.push_back("-Wno-everything");
        try {
            const auto r = proc::run(argv, options(cfg, dir));
            finish(out, r, "clang-tidy took too long");
            for (auto& f : parse_clang_tidy(r.out, dir)) out.findings.push_back(std::move(f));
        } catch (const std::exception& e) {
            out.run.status = "failed";
            out.run.detail = e.what();
        }
    }
    out.run.findings = static_cast<int>(out.findings.size());
    return out;
}

AnalyzerOutput run_cppcheck(const Config::Analyzers& cfg, const std::string& dir, const std::vector<std::string>& files) {
    AnalyzerOutput out;
    out.run.name = "cppcheck";
    out.run.status = "ok";
    if (cfg.cppcheck.empty()) {
        out.run.status = "skipped";
        out.run.detail = "disabled";
        return out;
    }
    out.run.version = version_of(cfg.cppcheck, "--version", "Cppcheck ");
    if (out.run.version.empty()) {
        out.run.status = "skipped";
        out.run.detail = cfg.cppcheck + " not found";
        return out;
    }
    std::vector<std::string> sources;
    for (const auto& f : files) {
        if (is_c(f) || is_cxx(f)) sources.push_back(f);
    }
    if (sources.empty()) {
        out.run.status = "skipped";
        out.run.detail = "no C or C++ files";
        return out;
    }
    std::vector<std::string> argv = {cfg.cppcheck, "--enable=warning,portability", "--inconclusive", "--quiet", "--std=" + cfg.cxx_std,
                                     "--suppress=missingIncludeSystem", "--suppress=missingInclude",
                                     "--template={file}|~|{line}|~|{column}|~|{severity}|~|{id}|~|{cwe}|~|{message}", "-I", dir};
    argv.insert(argv.end(), sources.begin(), sources.end());
    try {
        const auto r = proc::run(argv, options(cfg, dir));
        finish(out, r, "cppcheck took too long");
        out.findings = parse_cppcheck(r.err + "\n" + r.out, dir);
    } catch (const std::exception& e) {
        out.run.status = "failed";
        out.run.detail = e.what();
    }
    out.run.findings = static_cast<int>(out.findings.size());
    return out;
}

AnalyzerOutput run_semgrep(const Config::Analyzers& cfg, const std::string& dir, const std::vector<std::string>& files) {
    AnalyzerOutput out;
    out.run.name = "semgrep";
    out.run.status = "ok";
    if (cfg.semgrep.empty()) {
        out.run.status = "skipped";
        out.run.detail = "disabled (analyzers.semgrep)";
        return out;
    }
    std::vector<std::string> argv = {cfg.semgrep, "scan", "--config", cfg.semgrep_rules, "--metrics=off", "--disable-version-check",
                                     "--json", "--quiet", "--no-git-ignore"};
    argv.insert(argv.end(), files.begin(), files.end());
    try {
        const auto r = proc::run(argv, options(cfg, dir));
        finish(out, r, "semgrep took too long");
        out.findings = parse_semgrep(r.out, dir);
        if (r.exit_code != 0 && r.exit_code != 1 && out.findings.empty() && out.run.status == "ok") {
            out.run.status = "failed";
            out.run.detail = "exit status " + std::to_string(r.exit_code);
        }
    } catch (const std::exception& e) {
        out.run.status = "failed";
        out.run.detail = e.what();
    }
    out.run.findings = static_cast<int>(out.findings.size());
    return out;
}

}  // namespace opca::review
