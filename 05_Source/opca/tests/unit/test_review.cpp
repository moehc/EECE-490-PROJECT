// Review units: built-in rules on the seeded fixtures and on focused snippets, analyzer output
// parsers, request validation, diffs, merging, SARIF, and the triage answer format.

#include "opca/review/analyzers.hpp"
#include "opca/review/finding.hpp"
#include "opca/review/review.hpp"
#include "opca/review/rules.hpp"
#include "opca/review/triage.hpp"
#include "test_env.hpp"

#include <gtest/gtest.h>

#include <fstream>
#include <map>
#include <sstream>

namespace {

using namespace opca::review;
using json = nlohmann::json;

std::string fixture(const std::string& name) {
    return opca::testing::read_file(std::string(OPCA_SOURCE_DIR) + "/tests/fixtures/review/" + name);
}

// Line numbers of "SEEDED CWE-<n>" markers: cwe -> line.
std::map<int, int> seeded(const std::string& text) {
    std::map<int, int> out;
    std::istringstream in(text);
    std::string line;
    for (int n = 1; std::getline(in, line); ++n) {
        const auto p = line.find("SEEDED CWE-");
        if (p != std::string::npos && p + 11 < line.size() && std::isdigit(static_cast<unsigned char>(line[p + 11]))) {
            out[std::stoi(line.substr(p + 11))] = n;
        }
    }
    return out;
}

std::vector<Finding> scan_all(const SourceFile& f) {
    auto a = builtin_scan(f);
    for (auto& s : secret_scan(f)) a.push_back(std::move(s));
    return merge_findings(std::move(a));
}

std::vector<std::string> rules_of(const std::vector<Finding>& fs) {
    std::vector<std::string> out;
    for (const auto& f : fs) out.push_back(f.rule + "@" + std::to_string(f.line));
    return out;
}

// ---- the seeded fixtures (acceptance: SQL injection, buffer overflow, hardcoded secret, path traversal) ----

class SeededFixture : public ::testing::TestWithParam<std::string> {};

TEST_P(SeededFixture, EverySeededVulnerabilityIsReportedOnItsLine) {
    const std::string name = GetParam();
    const SourceFile f{name, fixture(name)};
    const auto expected = seeded(f.content);
    ASSERT_GE(expected.size(), 3u);
    const auto found = scan_all(f);
    for (const auto& [cwe, line] : expected) {
        const bool hit = std::any_of(found.begin(), found.end(), [&](const Finding& x) { return x.cwe == cwe && x.line == line; });
        EXPECT_TRUE(hit) << name << ": CWE-" << cwe << " at line " << line << " not reported; got "
                         << ::testing::PrintToString(rules_of(found));
    }
    for (const auto& x : found) {
        EXPECT_EQ(expected.count(x.cwe), 1u) << "unexpected " << x.rule << " at line " << x.line;
        EXPECT_GE(x.severity, Severity::High);
        EXPECT_FALSE(x.snippet.empty());
    }
}

TEST_P(SeededFixture, TheSafeVersionsAreNotReported) {
    const std::string name = "safe" + GetParam().substr(GetParam().find('.'));
    const auto found = scan_all(SourceFile{name, fixture(name)});
    EXPECT_TRUE(found.empty()) << ::testing::PrintToString(rules_of(found));
}

INSTANTIATE_TEST_SUITE_P(Review, SeededFixture, ::testing::Values("vulnerable.cpp", "vulnerable.py"));

TEST(ReviewRules, SecretsAreNotRepeatedInSnippets) {
    const SourceFile f{"a.cpp", "const char* kToken = \"ghp_aBcDeFgHiJkLmNoPqRsTuVwXyZ0123456789\";\n"};
    const auto found = secret_scan(f);
    ASSERT_EQ(found.size(), 1u);
    EXPECT_EQ(found[0].snippet.find("ghp_"), std::string::npos) << found[0].snippet;
    EXPECT_NE(found[0].snippet.find("<redacted>"), std::string::npos);
}

// ---- focused C/C++ rules ----

std::vector<Finding> cpp(const std::string& body) { return builtin_scan(SourceFile{"t.cpp", body}); }

bool has(const std::vector<Finding>& fs, const std::string& rule) {
    return std::any_of(fs.begin(), fs.end(), [&](const Finding& f) { return f.rule == rule; });
}

TEST(ReviewRules, SqlBuiltManyWays) {
    EXPECT_TRUE(has(cpp(R"(void f(MYSQL* c, const char* id) {
    char q[256];
    sprintf(q, "DELETE FROM jobs WHERE id = %s", id);
    mysql_query(c, q);
})"),
                    "OPCA-SQLI"));
    EXPECT_TRUE(has(cpp(R"(void f(pqxx::work& w, const std::string& u) {
    std::ostringstream ss;
    ss << "SELECT * FROM t WHERE u = '" << u << "'";
    w.exec(ss.str());
})"),
                    "OPCA-SQLI"));
    EXPECT_TRUE(has(cpp(R"(void f(sqlite3* db, int id) {
    sqlite3_exec(db, ("UPDATE t SET x = 1 WHERE id = " + std::to_string(id)).c_str(), 0, 0, 0);
})"),
                    "OPCA-SQLI"));
    // Constant SQL and bound parameters are fine.
    EXPECT_FALSE(has(cpp(R"(void f(sqlite3* db) { sqlite3_exec(db, "DELETE FROM sessions WHERE expired = 1", 0, 0, 0); })"), "OPCA-SQLI"));
    EXPECT_FALSE(has(cpp(R"(void f(sqlite3* db, const std::string& sql) { sqlite3_exec(db, sql.c_str(), 0, 0, 0); })"), "OPCA-SQLI"));
}

TEST(ReviewRules, BufferOverflows) {
    EXPECT_TRUE(has(cpp("void f() { char b[16]; gets(b); }"), "OPCA-BUF-GETS"));
    EXPECT_TRUE(has(cpp("void f(const char* s) { char b[16]; strcat(b, s); }"), "OPCA-BUF-UNBOUNDED"));
    EXPECT_TRUE(has(cpp("void f(const char* s) { char b[16]; sprintf(b, \"%s!\", s); }"), "OPCA-BUF-UNBOUNDED"));
    EXPECT_FALSE(has(cpp("void f() { char b[16]; strcpy(b, \"short\"); }"), "OPCA-BUF-UNBOUNDED"));  // fits
    EXPECT_TRUE(has(cpp("void f() { char b[4]; strcpy(b, \"too long\"); }"), "OPCA-BUF-UNBOUNDED"));
    EXPECT_TRUE(has(cpp("void f() { char name[32]; scanf(\"%s\", name); }"), "OPCA-BUF-SCANF"));
    EXPECT_FALSE(has(cpp("void f() { char name[32]; scanf(\"%31s\", name); }"), "OPCA-BUF-SCANF"));
    EXPECT_TRUE(has(cpp("void f(const char* s, size_t n) { char b[16]; memcpy(b, s, n); }"), "OPCA-BUF-MEMCPY"));
    EXPECT_FALSE(has(cpp("void f(const char* s) { char b[16]; memcpy(b, s, sizeof(b)); }"), "OPCA-BUF-MEMCPY"));
    EXPECT_FALSE(has(cpp("void f(const char* s) { char b[16]; memcpy(b, s, 8); }"), "OPCA-BUF-MEMCPY"));
}

TEST(ReviewRules, CommandsFormatsAndPaths) {
    EXPECT_TRUE(has(cpp("void f(const std::string& h) { std::string c = \"ping -c1 \" + h; system(c.c_str()); }"), "OPCA-CMD-INJECTION"));
    EXPECT_FALSE(has(cpp("void f() { system(\"sync\"); }"), "OPCA-CMD-INJECTION"));
    EXPECT_TRUE(has(cpp("void f(const char* msg) { printf(msg); }"), "OPCA-FORMAT-STRING"));
    EXPECT_FALSE(has(cpp("void f(const char* msg) { printf(\"%s\", msg); }"), "OPCA-FORMAT-STRING"));
    EXPECT_TRUE(has(cpp("FILE* f(const std::string& n) { return fopen((\"/data/\" + n).c_str(), \"r\"); }"), "OPCA-PATH-TRAVERSAL"));
    EXPECT_FALSE(has(cpp("FILE* f(const char* p) { return fopen(p, \"r\"); }"), "OPCA-PATH-TRAVERSAL"));  // passed through
    EXPECT_FALSE(has(cpp(R"(FILE* f(const std::string& n) {
    std::string p = "/data/" + n;
    char real[4096];
    if (!realpath(p.c_str(), real) || strncmp(real, "/data/", 6) != 0) return nullptr;
    return fopen(real, "r");
})"),
                     "OPCA-PATH-TRAVERSAL"));
}

TEST(ReviewRules, Python) {
    auto py = [](const std::string& s) { return builtin_scan(SourceFile{"t.py", s}); };
    EXPECT_TRUE(has(py("def f(c, n):\n    c.execute(\"SELECT * FROM t WHERE n = '%s'\" % n)\n"), "OPCA-SQLI"));
    EXPECT_TRUE(has(py("def f(c, n):\n    q = \"SELECT * FROM t WHERE n = '{}'\".format(n)\n    c.execute(q)\n"), "OPCA-SQLI"));
    EXPECT_TRUE(has(py("def f(c, n):\n    c.execute(\"SELECT * FROM t WHERE n = '\" + n + \"'\")\n"), "OPCA-SQLI"));
    EXPECT_FALSE(has(py("def f(c, n):\n    c.execute(\"SELECT * FROM t WHERE n = ?\", (n,))\n"), "OPCA-SQLI"));
    EXPECT_TRUE(has(py("import subprocess\ndef f(h):\n    subprocess.run('ping ' + h, shell=True)\n"), "OPCA-CMD-INJECTION"));
    EXPECT_FALSE(has(py("import subprocess\ndef f(h):\n    subprocess.run(['ping', h])\n"), "OPCA-CMD-INJECTION"));
    EXPECT_TRUE(has(py("import os\ndef f(h):\n    os.system(f'ping {h}')\n"), "OPCA-CMD-INJECTION"));
    EXPECT_TRUE(has(py("import pickle\ndef f(b):\n    return pickle.loads(b)\n"), "OPCA-DESERIALIZATION"));
    EXPECT_TRUE(has(py("import yaml\ndef f(b):\n    return yaml.load(b)\n"), "OPCA-DESERIALIZATION"));
    EXPECT_FALSE(has(py("import yaml\ndef f(b):\n    return yaml.load(b, Loader=yaml.SafeLoader)\n"), "OPCA-DESERIALIZATION"));
    EXPECT_TRUE(has(py("def f(e):\n    return eval(e)\n"), "OPCA-EVAL"));
    EXPECT_TRUE(builtin_scan(SourceFile{"notes.txt", "strcpy(a, b)"}).empty());
}

// ---- analyzer output parsers ----

TEST(ReviewAnalyzers, ParsesClangTidyCppcheckAndSemgrep) {
    const auto ct = parse_clang_tidy(
        "/tmp/job/src/a.cpp:12:5: warning: Call to function 'strcpy' is insecure [clang-analyzer-security.insecureAPI.strcpy]\n"
        "/tmp/job/src/a.cpp:1:10: error: 'x.h' file not found [clang-diagnostic-error]\n"
        "   12 |     strcpy(a, b);\n",
        "/tmp/job");
    ASSERT_EQ(ct.size(), 1u);
    EXPECT_EQ(ct[0].file, "src/a.cpp");
    EXPECT_EQ(ct[0].line, 12);
    EXPECT_EQ(ct[0].cwe, 120);
    EXPECT_EQ(ct[0].severity, Severity::High);
    EXPECT_EQ(ct[0].rule, "clang-tidy/clang-analyzer-security.insecureAPI.strcpy");

    const auto cc = parse_cppcheck(
        "/tmp/job/b.c|~|7|~|3|~|error|~|bufferAccessOutOfBounds|~|788|~|Buffer is accessed out of bounds: buf\n"
        "/tmp/job/b.c|~|1|~|0|~|information|~|missingIncludeSystem|~|0|~|Include file not found\n"
        "garbage line\n",
        "/tmp/job");
    ASSERT_EQ(cc.size(), 1u);
    EXPECT_EQ(cc[0].file, "b.c");
    EXPECT_EQ(cc[0].cwe, 788);
    EXPECT_EQ(cc[0].severity, Severity::High);

    const auto sg = parse_semgrep(R"({"results":[{"check_id":"rules.sqli","path":"/tmp/job/app.py","start":{"line":4,"col":5},
        "end":{"line":4,"col":40},"extra":{"message":"sqli","severity":"ERROR","metadata":{"cwe":["CWE-89: SQL Injection"],"confidence":"HIGH"}}}]})",
                                  "/tmp/job");
    ASSERT_EQ(sg.size(), 1u);
    EXPECT_EQ(sg[0].file, "app.py");
    EXPECT_EQ(sg[0].cwe, 89);
    EXPECT_EQ(sg[0].confidence, "high");
    EXPECT_TRUE(parse_semgrep("not json", "/x").empty());
    EXPECT_EQ(clang_tidy_cwe("cert-env33-c"), 78);
    EXPECT_EQ(clang_tidy_cwe("bugprone-branch-clone"), 0);
}

// ---- requests, diffs, merging, output ----

TEST(ReviewRequest, ValidatesFilesAndOptions) {
    Config cfg;
    cfg.review.max_files = 2;
    const auto ok = parse_request(json::parse(R"({"files":[{"path":"src/a.cpp","content":"int x;"}],
        "options":{"llm":false,"analyzers":["builtin","secrets"]}})"),
                                  cfg);
    EXPECT_EQ(ok.files.size(), 1u);
    EXPECT_FALSE(ok.llm);
    EXPECT_EQ(ok.analyzers.size(), 2u);
    auto bad = [&](const char* body) { EXPECT_THROW(parse_request(json::parse(body), cfg), RequestError) << body; };
    bad(R"({})");
    bad(R"({"files":[]})");
    bad(R"({"files":[{"path":"../etc/passwd","content":"x"}]})");
    bad(R"({"files":[{"path":"/etc/passwd","content":"x"}]})");
    bad(R"({"files":[{"path":"a/./b.c","content":"x"}]})");
    bad(R"({"files":[{"path":"a.c","content":"x"},{"path":"a.c","content":"y"}]})");
    bad(R"({"files":[{"path":"a.c","content":"x"},{"path":"b.c","content":"y"},{"path":"c.c","content":"z"}]})");
    bad(R"({"files":[{"path":"a.c","content":5}]})");
    bad(R"({"files":[{"path":"a.c","content":"x"}],"options":{"analyzers":["rm -rf"]}})");
    EXPECT_TRUE(safe_relative_path("src/net/http.cpp"));
    EXPECT_FALSE(safe_relative_path(".git/config"));
    EXPECT_FALSE(safe_relative_path("a\\b"));
    EXPECT_FALSE(safe_relative_path(std::string("a\nb")));
}

TEST(ReviewDiff, AddedLinesPerFile) {
    const std::string diff = "diff --git a/src/a.cpp b/src/a.cpp\n--- a/src/a.cpp\n+++ b/src/a.cpp\n@@ -10,3 +10,4 @@ void f()\n"
                             " int x = 1;\n-int y = 2;\n+int y = 3;\n+int z = 4;\n int w = 5;\n@@ -40 +41 @@\n-a\n+b\n"
                             "--- /dev/null\n+++ b/new.py\n@@ -0,0 +1,2 @@\n+import os\n+print(1)\n";
    const auto c = changed_lines(diff);
    EXPECT_EQ(c.at("src/a.cpp"), (std::set<int>{11, 12, 41}));
    EXPECT_EQ(c.at("new.py"), (std::set<int>{1, 2}));
}

TEST(ReviewFindings, MergeKeepsOneFindingPerLineAndCwe) {
    Finding a;
    a.rule = "clang-tidy/clang-analyzer-security.insecureAPI.strcpy";
    a.tools = {"clang-tidy"};
    a.cwe = 120;
    a.severity = Severity::High;
    a.file = "a.cpp";
    a.line = 5;
    a.confidence = "medium";
    Finding b = a;
    b.rule = "OPCA-BUF-UNBOUNDED";
    b.tools = {"opca-rules"};
    Finding c = a;
    c.line = 9;
    c.severity = Severity::Low;
    const auto m = merge_findings({c, a, b});
    ASSERT_EQ(m.size(), 2u);
    EXPECT_EQ(m[0].rule, "OPCA-BUF-UNBOUNDED");  // the built-in wording wins
    EXPECT_EQ(m[0].tools.size(), 2u);
    EXPECT_EQ(m[0].confidence, "high");  // two tools agree
    EXPECT_EQ(m[1].line, 9);             // sorted by severity
}

TEST(ReviewOutput, SarifCarriesRulesCwesAndLocations) {
    Report r;
    r.id = "r1";
    for (const auto& f : scan_all(SourceFile{"src/vulnerable.cpp", fixture("vulnerable.cpp")})) r.findings.push_back(f);
    r.findings[0].triage.done = true;
    r.findings[0].triage.verdict = "true_positive";
    r.findings[0].triage.severity = "high";
    r.findings[0].triage.explanation = "Name is user input.";
    r.tools.push_back({"cppcheck", "2.13", "skipped", "not installed", 0, 0});
    const json s = to_sarif(r);
    EXPECT_EQ(s["version"], "2.1.0");
    const auto& run = s["runs"][0];
    EXPECT_EQ(run["tool"]["driver"]["name"], "opca-review");
    EXPECT_EQ(run["results"].size(), r.findings.size());
    std::set<std::string> cwes;
    for (const auto& rule : run["tool"]["driver"]["rules"]) {
        for (const auto& t : rule["properties"]["tags"]) cwes.insert(t.get<std::string>());
    }
    for (const char* c : {"external/cwe/cwe-89", "external/cwe/cwe-120", "external/cwe/cwe-798", "external/cwe/cwe-22"}) {
        EXPECT_TRUE(cwes.count(c)) << c;
    }
    const auto& res = run["results"][0];
    EXPECT_EQ(res["level"], "error");
    EXPECT_EQ(res["locations"][0]["physicalLocation"]["artifactLocation"]["uri"], "src/vulnerable.cpp");
    EXPECT_GT(res["locations"][0]["physicalLocation"]["region"]["startLine"].get<int>(), 0);
    EXPECT_EQ(run["tool"]["driver"]["rules"][static_cast<size_t>(res["ruleIndex"].get<int>())]["id"], res["ruleId"]);
    EXPECT_EQ(res["properties"]["triage"]["verdict"], "true_positive");
    EXPECT_EQ(run["invocations"][0]["toolExecutionNotifications"].size(), 1u);
    const json j = to_json(r);
    EXPECT_EQ(j["summary"]["findings"], r.findings.size());
    EXPECT_EQ(j["findings"][0]["triage"]["done"], true);
}

TEST(ReviewTriage, AnswerFormatAndPrompt) {
    Triage t;
    EXPECT_TRUE(parse_triage(R"({"verdict":"true_positive","severity":"high","explanation":"e","fix":"f","patch":""})", t));
    EXPECT_TRUE(t.done);
    EXPECT_EQ(t.verdict, "true_positive");
    Triage bad;
    EXPECT_FALSE(parse_triage(R"({"verdict":"maybe","severity":"high"})", bad));
    EXPECT_FALSE(bad.done);
    EXPECT_FALSE(parse_triage("{\"verdict\":\"true_pos", bad));  // cut off
    EXPECT_NE(triage_grammar().find("root ::="), std::string::npos);
    Finding f;
    f.rule = "OPCA-SQLI";
    f.cwe = 89;
    f.file = "a.cpp";
    f.line = 3;
    f.message = "m";
    const std::string p = triage_prompt(f, "l1\nl2\nl3\nl4\n", 1);
    EXPECT_NE(p.find("    3> l3"), std::string::npos) << p;
    EXPECT_NE(p.find("    2  l2"), std::string::npos);
    EXPECT_EQ(p.find("l1"), std::string::npos);
    EXPECT_NE(p.find("--- a/a.cpp"), std::string::npos);
}

}  // namespace
