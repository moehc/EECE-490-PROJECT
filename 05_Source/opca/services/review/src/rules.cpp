#include "opca/review/rules.hpp"

#include "opca/secrets/secrets.hpp"

#include <tree_sitter/api.h>

#include <algorithm>
#include <cctype>
#include <cstring>
#include <functional>
#include <memory>
#include <set>

extern "C" {
const TSLanguage* tree_sitter_c(void);
const TSLanguage* tree_sitter_cpp(void);
const TSLanguage* tree_sitter_python(void);
}

namespace opca::review {

namespace {

std::string lower(std::string_view s) {
    std::string out(s);
    for (auto& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

bool has_sql(std::string_view text) {
    const std::string t = lower(text);
    auto has = [&](const char* a) { return t.find(a) != std::string::npos; };
    return (has("select ") && has(" from ")) || has("insert into") || (has("update ") && has(" set ")) || has("delete from") ||
           (has(" where ") && (has("select") || has("update") || has("delete"))) || has("drop table") || has("create table");
}

TSNode field(TSNode n, const char* name) { return ts_node_child_by_field_name(n, name, static_cast<uint32_t>(std::strlen(name))); }
std::string_view type_of(TSNode n) { return ts_node_type(n); }
bool null(TSNode n) { return ts_node_is_null(n); }

class Scanner {
public:
    Scanner(const SourceFile& f, Lang lang) : f_(f), src_(f.content), lang_(lang) {}

    std::vector<Finding> run(TSNode root) {
        walk(root);
        return std::move(out_);
    }

private:
    // ---- helpers ----

    std::string text(TSNode n) const {
        if (null(n)) return {};
        const uint32_t b = ts_node_start_byte(n), e = ts_node_end_byte(n);
        return e > b && e <= src_.size() ? std::string(src_.substr(b, e - b)) : std::string();
    }

    bool python() const { return lang_ == Lang::Python; }

    std::vector<TSNode> args(TSNode call) const {
        std::vector<TSNode> out;
        const TSNode a = field(call, "arguments");
        if (null(a)) return out;
        const uint32_t k = ts_node_named_child_count(a);
        for (uint32_t i = 0; i < k; ++i) {
            const TSNode c = ts_node_named_child(a, i);
            if (type_of(c) == "comment") continue;
            out.push_back(c);
        }
        return out;
    }

    TSNode keyword_arg(TSNode call, const char* name) const {
        for (const TSNode a : args(call)) {
            if (type_of(a) == "keyword_argument" && text(field(a, "name")) == name) return field(a, "value");
        }
        return TSNode{};
    }

    // Last segment and full text of the callee: "cursor.execute" -> ("execute", "cursor.execute").
    std::pair<std::string, std::string> callee(TSNode call) const {
        TSNode fn = field(call, "function");
        if (null(fn)) return {};
        const std::string full = text(fn);
        const auto t = type_of(fn);
        TSNode last = fn;
        if (t == "field_expression") last = field(fn, "field");
        else if (t == "qualified_identifier") last = field(fn, "name");
        else if (t == "attribute") last = field(fn, "attribute");
        else if (t == "template_function") last = field(fn, "name");
        std::string name = text(last);
        if (const auto lt = name.find('<'); lt != std::string::npos) name.resize(lt);
        if (const auto sc = name.rfind("::"); sc != std::string::npos) name = name.substr(sc + 2);
        return {name, full};
    }

    bool is_string_literal(TSNode n) const {
        const auto t = type_of(n);
        if (t == "string_literal" || t == "raw_string_literal" || t == "char_literal") return true;
        if (t == "concatenated_string") {
            const uint32_t k = ts_node_named_child_count(n);
            for (uint32_t i = 0; i < k; ++i) {
                if (!is_string_literal(ts_node_named_child(n, i))) return false;
            }
            return true;
        }
        if (t == "string") {  // Python: an f-string has interpolations
            const uint32_t k = ts_node_named_child_count(n);
            for (uint32_t i = 0; i < k; ++i) {
                if (type_of(ts_node_named_child(n, i)) == "interpolation") return false;
            }
            return true;
        }
        return false;
    }

    bool is_constant(TSNode n) const {
        const auto t = type_of(n);
        return is_string_literal(n) || t == "number_literal" || t == "integer" || t == "float" || t == "true" || t == "false" ||
               t == "null" || t == "nullptr" || t == "none";
    }

    // x.c_str(), x.data(), x.str(), std::string(x) -> x
    TSNode strip_conversions(TSNode n) const {
        for (int guard = 0; guard < 4 && !null(n); ++guard) {
            if (type_of(n) == "parenthesized_expression" && ts_node_named_child_count(n) == 1) {
                n = ts_node_named_child(n, 0);
                continue;
            }
            if (type_of(n) != "call_expression" && type_of(n) != "call") break;
            const auto [name, full] = callee(n);
            const auto a = args(n);
            TSNode fn = field(n, "function");
            if ((name == "c_str" || name == "data" || name == "str" || name == "toStdString") && a.empty()) {
                n = type_of(fn) == "field_expression" ? field(fn, "argument") : field(fn, "object");
                continue;
            }
            if ((full == "std::string" || full == "string" || full == "str") && a.size() == 1) {
                n = a[0];
                continue;
            }
            break;
        }
        return n;
    }

    TSNode enclosing_function(TSNode n) const {
        for (TSNode p = ts_node_parent(n); !null(p); p = ts_node_parent(p)) {
            const auto t = type_of(p);
            if (t == "function_definition" || t == "lambda_expression" || t == "function_declaration" || t == "method_definition") return p;
        }
        return TSNode{};
    }

    // Visits every node under `n` (pre-order).
    void each(TSNode n, const std::function<void(TSNode)>& fn) const {
        fn(n);
        const uint32_t k = ts_node_named_child_count(n);
        for (uint32_t i = 0; i < k; ++i) each(ts_node_named_child(n, i), fn);
    }

    // Values assigned to identifier `name` in `scope` before byte `before`, with the operator
    // ("=", "+=", "<<" for stream insertion, "sprintf" for sprintf-family targets).
    std::vector<std::pair<std::string, TSNode>> definitions(const std::string& name, TSNode scope, uint32_t before) const {
        std::vector<std::pair<std::string, TSNode>> out;
        if (null(scope)) scope = root_;
        each(scope, [&](TSNode n) {
            if (ts_node_start_byte(n) >= before) return;
            const auto t = type_of(n);
            if (t == "init_declarator") {
                TSNode d = field(n, "declarator");
                while (!null(d) && type_of(d) != "identifier" && !null(field(d, "declarator"))) d = field(d, "declarator");
                if (text(d) == name) {
                    const TSNode v = field(n, "value");
                    if (!null(v)) {
                        if (type_of(v) == "argument_list" || type_of(v) == "initializer_list") {
                            const uint32_t k = ts_node_named_child_count(v);
                            for (uint32_t i = 0; i < k; ++i) out.emplace_back("=", ts_node_named_child(v, i));
                        } else {
                            out.emplace_back("=", v);
                        }
                    }
                }
            } else if (t == "assignment_expression" || t == "assignment" || t == "augmented_assignment") {
                if (text(field(n, "left")) == name) {
                    const std::string op = t == "assignment" ? "=" : text(field(n, "operator"));
                    out.emplace_back(op.empty() ? "=" : op, field(n, "right"));
                }
            } else if (t == "binary_expression" && text(field(n, "operator")) == "<<") {
                // ss << "SELECT" << name: the leftmost operand is the stream
                TSNode l = n;
                while (type_of(l) == "binary_expression" && text(field(l, "operator")) == "<<") l = field(l, "left");
                if (text(l) == name && type_of(ts_node_parent(n)) != "binary_expression") out.emplace_back("<<", n);
            } else if (t == "call_expression") {
                const auto [fn, full] = callee(n);
                const auto a = args(n);
                if ((fn == "sprintf" || fn == "snprintf" || fn == "vsprintf" || fn == "vsnprintf" || fn == "strcat" || fn == "strcpy" ||
                     fn == "strncat") &&
                    !a.empty() && text(a[0]) == name) {
                    out.emplace_back("sprintf", n);
                }
            }
        });
        return out;
    }

    struct Taint {
        bool dynamic = false;  // contains non-constant data
        bool sql = false;      // contains an SQL keyword pattern in a constant part
        bool joined = false;   // built by joining a constant part with a non-constant part
    };

    Taint analyse(TSNode e, TSNode scope, uint32_t before, int depth = 0) const {
        Taint r;
        if (null(e) || depth > 6) return r;
        e = strip_conversions(e);
        const auto t = type_of(e);
        if (is_string_literal(e)) {
            r.sql = has_sql(text(e));
            return r;
        }
        if (is_constant(e)) return r;
        if (t == "string") {  // f-string
            r.dynamic = r.joined = true;
            r.sql = has_sql(text(e));
            return r;
        }
        if (t == "binary_expression" || t == "binary_operator") {
            const std::string op = text(field(e, "operator"));
            const Taint a = analyse(field(e, "left"), scope, before, depth + 1);
            const Taint b = analyse(field(e, "right"), scope, before, depth + 1);
            r.dynamic = a.dynamic || b.dynamic;
            r.sql = a.sql || b.sql;
            const bool joining = op == "+" || op == "%" || op == "<<" || op == "/";
            r.joined = a.joined || b.joined || (joining && r.dynamic);
            return r;
        }
        if (t == "call_expression" || t == "call") {
            const auto [name, full] = callee(e);
            const auto a = args(e);
            // "...".format(x), std::format("...", x), fmt::format, os.path.join(base, x), string concat helpers
            if (name == "format" || name == "join" || name == "concat" || name == "append" || name == "StrCat" ||
                name == "string_format" || name == "Sprintf") {
                TSNode fn = field(e, "function");
                if (type_of(fn) == "attribute") {  // "...".format(...)
                    const Taint obj = analyse(field(fn, "object"), scope, before, depth + 1);
                    r.sql = obj.sql;
                    r.dynamic = obj.dynamic;
                }
                for (const TSNode x : a) {
                    const Taint xt = analyse(type_of(x) == "keyword_argument" ? field(x, "value") : x, scope, before, depth + 1);
                    r.dynamic = r.dynamic || xt.dynamic || !is_constant(x);
                    r.sql = r.sql || xt.sql;
                }
                r.joined = r.dynamic;
                return r;
            }
            r.dynamic = true;  // any other call result: unknown data
            return r;
        }
        if (t == "identifier") return analyse_name(text(e), scope, before, depth);
        r.dynamic = true;  // member access, subscript, ...: not a constant
        return r;
    }

    Taint analyse_name(const std::string& name, TSNode scope, uint32_t before, int depth) const {
        Taint r;
        {
            const auto defs = definitions(name, scope, before);
            bool any_def = false;
            for (const auto& [op, v] : defs) {
                any_def = true;
                if (op == "sprintf") {
                    const auto a = args(v);
                    for (size_t i = 1; i < a.size(); ++i) {
                        const Taint x = analyse(a[i], scope, ts_node_start_byte(v), depth + 1);
                        r.sql = r.sql || x.sql;
                        if (!is_constant(a[i])) {
                            r.dynamic = true;
                            r.joined = true;
                        }
                    }
                    continue;
                }
                const Taint x = analyse(v, scope, ts_node_start_byte(v), depth + 1);
                r.sql = r.sql || x.sql;
                r.dynamic = r.dynamic || x.dynamic;
                r.joined = r.joined || x.joined || ((op == "+=" || op == "<<") && x.dynamic);
            }
            // A parameter or a variable with no visible definition: data from elsewhere.
            if (!any_def) r.dynamic = true;
            return r;
        }
    }

    bool function_mentions(TSNode fn, std::initializer_list<const char*> words) const {
        const std::string body = null(fn) ? std::string(src_) : text(fn);
        for (const char* w : words) {
            if (body.find(w) != std::string::npos) return true;
        }
        return false;
    }

    // Size of a fixed array named `name` declared in `scope` (or the file), 0 if unknown.
    long array_size(const std::string& name, TSNode scope) const {
        long size = 0;
        auto look = [&](TSNode s) {
            each(s, [&](TSNode n) {
                if (size || type_of(n) != "array_declarator") return;
                if (text(field(n, "declarator")) != name) return;
                const TSNode sz = field(n, "size");
                if (!null(sz) && type_of(sz) == "number_literal") size = std::strtol(text(sz).c_str(), nullptr, 0);
            });
        };
        if (!null(scope)) look(scope);
        if (!size) look(root_);
        return size;
    }

    void report(TSNode at, const char* rule, const std::string& message, const std::string& confidence = "high",
                const char* tool_rule_severity = nullptr) {
        const RuleInfo* info = find_builtin_rule(rule);
        Finding f;
        f.rule = rule;
        f.tools = {"opca-rules"};
        f.cwe = info ? info->cwe : 0;
        f.severity = info ? info->severity : Severity::Medium;
        if (tool_rule_severity) parse_severity(tool_rule_severity, f.severity);
        f.confidence = confidence;
        f.file = f_.path;
        f.line = static_cast<int>(ts_node_start_point(at).row) + 1;
        f.column = static_cast<int>(ts_node_start_point(at).column) + 1;
        f.end_line = static_cast<int>(ts_node_end_point(at).row) + 1;
        f.message = message;
        f.snippet = source_line(f_.content, f.line);
        out_.push_back(std::move(f));
    }

    // ---- rules ----

    void check_call(TSNode call) {
        const auto [name, full] = callee(call);
        if (name.empty()) return;
        const auto a = args(call);
        const TSNode fn = enclosing_function(call);
        const uint32_t at = ts_node_start_byte(call);

        // SQL injection
        static const std::set<std::string> c_sql = {"sqlite3_exec", "sqlite3_prepare", "sqlite3_prepare_v2", "sqlite3_prepare_v3",
                                                    "sqlite3_prepare16", "mysql_query", "mysql_real_query", "PQexec", "PQsendQuery",
                                                    "PQexecParams", "PQprepare"};
        static const std::set<std::string> method_sql = {"execute", "executemany", "executescript", "exec", "exec0", "exec1",
                                                         "exec_query", "query", "raw", "executeQuery", "executeUpdate", "prepare",
                                                         "mogrify", "run_sql", "read_sql"};
        int qi = -1;
        if (c_sql.count(name)) qi = (name == "PQprepare") ? 2 : 1;
        else if (method_sql.count(name) && full.find_first_of(".>") != std::string::npos) qi = 0;
        if (qi >= 0 && static_cast<int>(a.size()) > qi) {
            const Taint t = analyse(a[static_cast<size_t>(qi)], fn, at);
            if (t.dynamic && t.joined && t.sql) {
                report(call, "OPCA-SQLI", "SQL built from non-constant data (concatenation or formatting) is passed to " + name +
                                              "(); bind the values as parameters instead");
            } else if (t.dynamic && t.joined && c_sql.count(name)) {
                // A known SQL API, but the SQL keywords are not visible in this function.
                report(call, "OPCA-SQLI", "the query passed to " + name + "() is assembled from non-constant data", "medium");
            }
        }

        if (!python()) {
            // Buffer overflows
            if (name == "gets" || name == "_getws") {
                report(call, "OPCA-BUF-GETS", name + "() reads a line of any length into a fixed buffer; use fgets(buf, sizeof buf, stdin)");
            }
            static const std::set<std::string> unbounded = {"strcpy", "strcat", "wcscpy", "wcscat", "stpcpy", "sprintf", "vsprintf",
                                                            "lstrcpy", "lstrcpyA", "lstrcpyW", "lstrcat", "_mbscpy", "_tcscpy"};
            if (unbounded.count(name) && a.size() >= 2) {
                const std::string dest = text(strip_conversions(a[0]));
                const long n = array_size(dest, fn);
                bool fits = false;
                if ((name == "strcpy" || name == "wcscpy") && is_string_literal(a[1]) && n > 0) {
                    fits = static_cast<long>(text(a[1]).size()) - 2 < n;  // quotes counted, NUL needed
                }
                if (name == "sprintf" && a.size() == 2 && is_string_literal(a[1]) && text(a[1]).find('%') == std::string::npos && n > 0) {
                    fits = static_cast<long>(text(a[1]).size()) - 2 < n;
                }
                if (!fits) {
                    const std::string where = n > 0 ? " into '" + dest + "' (" + std::to_string(n) + " bytes)" : std::string();
                    const bool src_const = name.find("printf") == std::string::npos && is_string_literal(a[1]);
                    report(call, "OPCA-BUF-UNBOUNDED", name + "() does not limit how much it writes" + where +
                                                           "; use a bounded call with the destination size",
                           src_const ? "medium" : "high");
                }
            }
            static const std::set<std::string> scanf_family = {"scanf", "fscanf", "sscanf", "vscanf", "vfscanf", "vsscanf", "wscanf"};
            if (scanf_family.count(name)) {
                const size_t fi = (name == "scanf" || name == "vscanf" || name == "wscanf") ? 0 : 1;
                if (a.size() > fi && is_string_literal(a[fi])) {
                    const std::string f = text(a[fi]);
                    for (size_t i = 0; i + 1 < f.size(); ++i) {
                        if (f[i] != '%') continue;
                        size_t j = i + 1;
                        if (j < f.size() && f[j] == '*') continue;  // assignment suppressed
                        if (j < f.size() && (f[j] == 's' || f[j] == '[')) {
                            report(call, "OPCA-BUF-SCANF", name + "() reads %" + std::string(1, f[j]) + " without a field width");
                            break;
                        }
                        if (j < f.size() && f[j] == '%') ++i;
                    }
                }
            }
            static const std::set<std::string> sized_copy = {"memcpy", "memmove", "strncpy", "strncat", "wmemcpy", "wcsncpy", "bcopy"};
            if (sized_copy.count(name) && a.size() >= 3) {
                const std::string dest = text(strip_conversions(a[0]));
                const long n = array_size(dest, fn);
                const std::string size = text(a[2]);
                if (n > 0) {
                    bool ok = size.find("sizeof(" + dest + ")") != std::string::npos || size.find("sizeof " + dest) != std::string::npos ||
                              size.find("std::size(" + dest + ")") != std::string::npos;
                    if (type_of(a[2]) == "number_literal") ok = std::strtol(size.c_str(), nullptr, 0) <= n;
                    if (!ok) {
                        report(call, "OPCA-BUF-MEMCPY", name + "() copies '" + size + "' bytes into '" + dest + "' (" + std::to_string(n) +
                                                            " bytes) without bounding the size by the destination");
                    }
                }
            }
            // Format strings
            static const std::set<std::string> fmt0 = {"printf", "vprintf", "wprintf"};
            static const std::set<std::string> fmt1 = {"fprintf", "vfprintf", "sprintf", "vsprintf", "syslog", "dprintf", "fwprintf"};
            static const std::set<std::string> fmt2 = {"snprintf", "vsnprintf"};
            size_t fi = 99;
            if (fmt0.count(name)) fi = 0;
            else if (fmt1.count(name)) fi = 1;
            else if (fmt2.count(name)) fi = 2;
            if (fi < a.size() && !is_string_literal(a[fi])) {
                const Taint t = analyse(a[fi], fn, at);
                if (t.dynamic) report(call, "OPCA-FORMAT-STRING", "the format string of " + name + "() is not a constant", "medium");
            }
        }

        // Command injection
        static const std::set<std::string> shell_c = {"system", "popen", "_popen", "execl", "execlp", "execle", "WinExec", "ShellExecuteA"};
        static const std::set<std::string> shell_py = {"os.system", "os.popen", "commands.getoutput", "commands.getstatusoutput"};
        bool shell = (!python() && shell_c.count(name) && full.find('.') == std::string::npos) || (python() && shell_py.count(full));
        if (python() && full.rfind("subprocess.", 0) == 0) {
            const TSNode sh = keyword_arg(call, "shell");
            shell = !null(sh) && text(sh) == "True";
        }
        if (shell && !a.empty() && type_of(a[0]) != "keyword_argument") {
            const Taint t = analyse(a[0], fn, at);
            if (t.dynamic) report(call, "OPCA-CMD-INJECTION", "a shell command built from non-constant data is run by " + full + "()");
        }

        // Path traversal
        int pi = -1;
        if (!python()) {
            if (name == "fopen" || name == "freopen" || name == "creat" || name == "_wfopen" || name == "fopen_s") pi = name == "fopen_s" ? 1 : 0;
            else if (name == "open" && (full == "open" || full == "::open" || full.find('.') != std::string::npos)) pi = 0;  // POSIX open or stream.open
            else if (name == "openat") pi = 1;
        } else {
            if (full == "open" || full == "io.open" || full == "os.open" || full == "codecs.open" || name == "send_file" ||
                full == "os.remove" || full == "os.unlink" || full == "shutil.rmtree") {
                pi = 0;
            }
        }
        if (pi >= 0 && static_cast<int>(a.size()) > pi) check_path(call, a[static_cast<size_t>(pi)], fn, at, full);

        if (python()) {
            if (full == "pickle.loads" || full == "pickle.load" || full == "cPickle.loads" || full == "marshal.loads" ||
                full == "dill.loads") {
                report(call, "OPCA-DESERIALIZATION", full + "() runs code embedded in the data; never use it on untrusted input");
            }
            if (full == "yaml.load" && null(keyword_arg(call, "Loader"))) {
                report(call, "OPCA-DESERIALIZATION", "yaml.load() without a SafeLoader can construct arbitrary objects; use yaml.safe_load()");
            }
            if ((full == "eval" || full == "exec") && !a.empty() && !is_constant(a[0])) {
                report(call, "OPCA-EVAL", full + "() of non-constant data runs arbitrary code");
            }
        }
    }

    void check_path(TSNode at_node, TSNode path, TSNode fn, uint32_t at, const std::string& what) {
        report_path(at_node, analyse(path, fn, at), fn, what);
    }

    void report_path(TSNode at_node, const Taint& t, TSNode fn, const std::string& what) {
        if (!t.dynamic || !t.joined) return;  // a constant path, or a value passed straight through
        if (function_mentions(fn, {"realpath", "canonical", "weakly_canonical", "lexically_normal", "abspath", "normpath",
                                   "resolve()", "secure_filename", "basename", "\"..\"", "'..'", "is_relative_to", "PathCchCanonicalize",
                                   "GetFullPathName"})) {
            return;  // the function canonicalises or checks the path
        }
        report(at_node, "OPCA-PATH-TRAVERSAL",
               "the path opened by " + what + "() joins a directory with non-constant data and is never canonicalised or checked, "
               "so \"../\" can escape the directory");
    }

    // ifstream f(path) / ofstream f(dir + name)
    void check_stream_declaration(TSNode decl) {
        const std::string type = text(field(decl, "type"));
        if (type.find("fstream") == std::string::npos) return;
        const TSNode fn = enclosing_function(decl);
        const uint32_t at = ts_node_start_byte(decl);
        const uint32_t k = ts_node_named_child_count(decl);
        for (uint32_t i = 0; i < k; ++i) {
            const TSNode d = ts_node_named_child(decl, i);
            if (type_of(d) == "init_declarator") {
                const TSNode v = field(d, "value");
                if (null(v) || type_of(v) != "argument_list" || ts_node_named_child_count(v) == 0) continue;
                check_path(d, ts_node_named_child(v, 0), fn, at, type);
            } else if (type_of(d) == "function_declarator") {
                // `std::ifstream in(path);` parses like a function declaration; its "parameter" is the argument.
                const TSNode params = field(d, "parameters");
                if (null(params) || ts_node_named_child_count(params) == 0) continue;
                const std::string arg = text(ts_node_named_child(params, 0));
                if (arg.find_first_of(" *&<(") != std::string::npos) continue;  // a real parameter list
                const Taint t = analyse_name(arg, fn, at, 0);
                report_path(d, t, fn, type);
            }
        }
    }

    void walk(TSNode n) {
        if (null(root_)) root_ = n;
        const auto t = type_of(n);
        if (t == "call_expression" || t == "call") check_call(n);
        else if (t == "declaration" && !python()) check_stream_declaration(n);
        const uint32_t k = ts_node_named_child_count(n);
        for (uint32_t i = 0; i < k; ++i) walk(ts_node_named_child(n, i));
    }

    const SourceFile& f_;
    std::string_view src_;
    Lang lang_;
    TSNode root_{};
    std::vector<Finding> out_;
};

struct ParserFree {
    void operator()(TSParser* p) const { ts_parser_delete(p); }
};
struct TreeFree {
    void operator()(TSTree* t) const { ts_tree_delete(t); }
};

}  // namespace

Lang language_of(const std::string& path) {
    const auto dot = path.rfind('.');
    if (dot == std::string::npos) return Lang::Other;
    const std::string ext = lower(path.substr(dot));
    if (ext == ".c") return Lang::C;
    if (ext == ".h" || ext == ".cc" || ext == ".cpp" || ext == ".cxx" || ext == ".hh" || ext == ".hpp" || ext == ".hxx" || ext == ".ipp" ||
        ext == ".inl") {
        return Lang::Cpp;
    }
    if (ext == ".py") return Lang::Python;
    if (ext == ".js" || ext == ".mjs" || ext == ".cjs" || ext == ".jsx") return Lang::JavaScript;
    if (ext == ".ts") return Lang::TypeScript;
    return Lang::Other;
}

std::string source_line(const std::string& content, int line) {
    size_t pos = 0;
    for (int i = 1; i < line && pos != std::string::npos; ++i) {
        pos = content.find('\n', pos);
        if (pos != std::string::npos) ++pos;
    }
    if (pos == std::string::npos || pos >= content.size()) return {};
    const size_t end = content.find('\n', pos);
    std::string s = content.substr(pos, end == std::string::npos ? std::string::npos : end - pos);
    const auto b = s.find_first_not_of(" \t");
    const auto e = s.find_last_not_of(" \t\r");
    s = b == std::string::npos ? std::string() : s.substr(b, e - b + 1);
    if (s.size() > 240) s.resize(240);
    return s;
}

std::vector<Finding> builtin_scan(const SourceFile& file) {
    const Lang lang = language_of(file.path);
    const TSLanguage* g = lang == Lang::C ? tree_sitter_c() : lang == Lang::Cpp ? tree_sitter_cpp() : lang == Lang::Python ? tree_sitter_python() : nullptr;
    if (!g) return {};
    std::unique_ptr<TSParser, ParserFree> parser(ts_parser_new());
    if (!ts_parser_set_language(parser.get(), g)) return {};
    std::unique_ptr<TSTree, TreeFree> tree(
        ts_parser_parse_string(parser.get(), nullptr, file.content.data(), static_cast<uint32_t>(file.content.size())));
    if (!tree) return {};
    Scanner s(file, lang);
    return s.run(ts_tree_root_node(tree.get()));
}

std::vector<Finding> secret_scan(const SourceFile& file) {
    std::vector<Finding> out;
    for (const auto& s : secrets::scan(file.content)) {
        Finding f;
        f.rule = s.high_confidence ? "OPCA-SECRET" : "OPCA-SECRET-ENTROPY";
        f.tools = {"opca-secrets"};
        f.cwe = 798;
        f.severity = s.high_confidence ? Severity::High : Severity::Low;
        f.confidence = s.high_confidence ? "high" : "low";
        f.file = file.path;
        f.line = s.line;
        f.column = s.column;
        f.end_line = s.line;
        f.message = s.high_confidence ? "hardcoded credential (" + s.rule + ")" : "a high-entropy string that may be a credential";
        // The snippet must not repeat the secret.
        std::string line = source_line(file.content, s.line);
        const std::string value = file.content.substr(s.begin, s.end - s.begin);
        if (const auto p = line.find(value.substr(0, std::min<size_t>(value.size(), 200))); p != std::string::npos && !value.empty()) {
            line.replace(p, std::min(value.size(), line.size() - p), "<redacted>");
        }
        f.snippet = line;
        out.push_back(std::move(f));
    }
    return out;
}

}  // namespace opca::review
