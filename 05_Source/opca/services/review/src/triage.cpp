#include "opca/review/triage.hpp"

#include "opca/common/log.hpp"
#include "opca/common/process.hpp"
#include "opca/review/rules.hpp"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <fstream>
#include <random>
#include <sstream>
#include <thread>

namespace opca::review {

namespace {

using json = nlohmann::json;

std::string read_secret(const std::string& path) {
    if (path.empty()) return {};
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot read " + path);
    std::stringstream ss;
    ss << in.rdbuf();
    std::string s = ss.str();
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.pop_back();
    return s;
}

const char* lang_label(const std::string& path) {
    switch (language_of(path)) {
        case Lang::C: return "C";
        case Lang::Cpp: return "C++";
        case Lang::Python: return "Python";
        case Lang::JavaScript: return "JavaScript";
        case Lang::TypeScript: return "TypeScript";
        case Lang::Other: return "source";
    }
    return "source";
}

}  // namespace

const std::string& triage_grammar() {
    // Bounded strings: a model that rambles still ends inside max_tokens with valid JSON.
    static const std::string g = R"(root ::= "{" ws "\"verdict\":" ws verdict "," ws "\"severity\":" ws severity "," ws "\"explanation\":" ws text400 "," ws "\"fix\":" ws text200 "," ws "\"patch\":" ws text1500 ws "}"
verdict ::= "\"true_positive\"" | "\"false_positive\"" | "\"uncertain\""
severity ::= "\"critical\"" | "\"high\"" | "\"medium\"" | "\"low\""
text400 ::= "\"" char{0,400} "\""
text200 ::= "\"" char{0,200} "\""
text1500 ::= "\"" char{0,1500} "\""
char ::= [^"\\\x7F\x00-\x1F] | "\\" (["\\/bfnrt] | "u" [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F])
ws ::= [ \t\n]{0,2}
)";
    return g;
}

std::string triage_prompt(const Finding& f, const std::string& content, int context_lines) {
    std::istringstream in(content);
    std::string line, code;
    const int from = std::max(1, f.line - context_lines);
    const int to = f.line + context_lines;
    for (int n = 1; std::getline(in, line) && n <= to; ++n) {
        if (n < from) continue;
        char num[16];
        std::snprintf(num, sizeof num, "%5d%s ", n, n == f.line ? ">" : " ");
        code += num + line + "\n";
    }
    std::ostringstream p;
    p << "File: " << f.file << " (" << lang_label(f.file) << ")\n"
      << "Finding: " << f.rule << (f.cwe ? " (CWE-" + std::to_string(f.cwe) + ")" : std::string()) << " at line " << f.line << ": "
      << f.message << "\n\nCode (the finding's line is marked with >):\n```\n" << code << "```\n\n"
      << "Answer with a JSON object:\n"
      << "- verdict: true_positive if this is a real problem in this code, false_positive if it is not, uncertain if the code shown "
         "is not enough to tell;\n"
      << "- severity: critical, high, medium or low, for this code;\n"
      << "- explanation: at most three sentences on why;\n"
      << "- fix: one sentence on what to change;\n"
      << "- patch: a unified diff that fixes it, with headers --- a/" << f.file << " and +++ b/" << f.file
      << ", correct @@ line numbers and three lines of context; an empty string if no small fix exists.";
    return p.str();
}

bool parse_triage(const std::string& answer, Triage& t) {
    json j;
    try {
        j = json::parse(answer);
    } catch (const json::exception&) {
        t.error = "the model's answer is not valid JSON";
        return false;
    }
    if (!j.is_object()) {
        t.error = "the model's answer is not a JSON object";
        return false;
    }
    const std::string verdict = j.value("verdict", std::string());
    Severity sev{};
    if ((verdict != "true_positive" && verdict != "false_positive" && verdict != "uncertain") ||
        !parse_severity(j.value("severity", std::string()), sev)) {
        t.error = "the model's answer has no valid verdict or severity";
        return false;
    }
    t.done = true;
    t.verdict = verdict;
    t.severity = severity_name(sev);
    t.explanation = j.value("explanation", std::string());
    t.fix = j.value("fix", std::string());
    t.patch = j.value("patch", std::string());
    return true;
}

Triager::Triager(const Config::Llm& llm, const Config::Analyzers& analyzers)
    : llm_(llm), analyzers_(analyzers), key_(read_secret(llm.api_key_file)) {}

bool Triager::patch_applies(const std::string& patch, const std::string& file, const std::string& dir) const {
    if (patch.empty() || analyzers_.git.empty()) return false;
    // Only the finding's file may change.
    std::istringstream in(patch);
    std::string line;
    int targets = 0;
    while (std::getline(in, line)) {
        if (line.rfind("+++ ", 0) == 0 || line.rfind("--- ", 0) == 0) {
            std::string p = line.substr(4);
            if (const auto tab = p.find('\t'); tab != std::string::npos) p.resize(tab);
            if (p == "/dev/null") return false;  // no creating or deleting files
            if (p.rfind("a/", 0) == 0 || p.rfind("b/", 0) == 0) p = p.substr(2);
            if (p != file) return false;
            ++targets;
        }
    }
    if (targets != 2) return false;
    thread_local std::mt19937_64 rng{std::random_device{}()};
    const std::string name = dir + "/.opca-patch-" + std::to_string(rng()) + ".diff";
    {
        std::ofstream out(name, std::ios::binary);
        out << patch;
        if (patch.back() != '\n') out << '\n';
    }
    bool ok = false;
    try {
        proc::Options o;
        o.cwd = dir;
        o.timeout_ms = 10000;
        o.env = {"PATH=/usr/bin:/bin", "HOME=/nonexistent", "LC_ALL=C", "GIT_CONFIG_NOSYSTEM=1", "GIT_CONFIG_GLOBAL=/dev/null"};
        const auto r = proc::run({analyzers_.git, "-c", "safe.directory=*", "apply", "--check", "-p1", "--whitespace=nowarn", name}, o);
        ok = r.exit_code == 0;
    } catch (const std::exception&) {
    }
    std::remove(name.c_str());
    return ok;
}

void Triager::triage_one(Finding& f, const std::string& content, const std::string& dir) const {
    const json body = {{"messages",
                        {{{"role", "system"},
                          {"content", "You are a senior application-security reviewer. You get one finding from a static analyzer "
                                      "and the code around it, and decide whether it is a real, exploitable problem in this code. "
                                      "Be precise and brief. Reply with the JSON object only."}},
                         {{"role", "user"}, {"content", triage_prompt(f, content, llm_.context_lines)}}}},
                       {"max_tokens", llm_.max_tokens},
                       {"temperature", 0},
                       {"grammar", triage_grammar()},
                       {"stream", false}};
    httplib::Client c(llm_.url);
    if (!llm_.ca_file.empty()) c.set_ca_cert_path(llm_.ca_file);
    if (llm_.url.rfind("https://", 0) == 0) c.enable_server_certificate_verification(true);
    c.set_connection_timeout(std::chrono::seconds(5));
    c.set_read_timeout(std::chrono::seconds(llm_.timeout_s));
    httplib::Headers h{{"X-OPCA-Role", "review"}};
    if (!key_.empty()) h.emplace("Authorization", "Bearer " + key_);
    const auto res = c.Post("/v1/chat/completions", h, body.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    if (!res) {
        f.triage.error = "the model service is unreachable (" + httplib::to_string(res.error()) + ")";
        return;
    }
    if (res->status != 200) {
        f.triage.error = "the model service answered " + std::to_string(res->status);
        return;
    }
    std::string answer;
    try {
        answer = json::parse(res->body)["choices"][0]["message"]["content"].get<std::string>();
    } catch (const std::exception&) {
        f.triage.error = "unexpected response from the model service";
        return;
    }
    if (!parse_triage(answer, f.triage)) return;
    if (!f.triage.patch.empty() && !patch_applies(f.triage.patch, f.file, dir)) {
        f.triage.patch.clear();  // a patch that does not apply is worse than none
        f.triage.fix += f.triage.fix.empty() ? "" : " ";
        f.triage.fix += "(The suggested patch did not apply to the reviewed code and was dropped.)";
    }
}

void Triager::run(std::vector<Finding>& findings, const std::map<std::string, std::string>& contents, const std::string& dir) const {
    if (!enabled()) return;
    std::vector<Finding*> todo;
    for (auto& f : findings) {
        if (static_cast<int>(todo.size()) >= llm_.max_findings) {
            f.triage.error = "not triaged (llm.max_findings)";
            continue;
        }
        if (contents.count(f.file)) todo.push_back(&f);
    }
    std::atomic<size_t> next{0};
    std::vector<std::thread> workers;
    for (int w = 0; w < llm_.parallel; ++w) {
        workers.emplace_back([&] {
            for (size_t i = next++; i < todo.size(); i = next++) {
                try {
                    triage_one(*todo[i], contents.at(todo[i]->file), dir);
                } catch (const std::exception& e) {
                    todo[i]->triage.error = e.what();
                }
            }
        });
    }
    for (auto& t : workers) t.join();
}

}  // namespace opca::review
