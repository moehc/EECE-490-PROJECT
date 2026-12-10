#include "opca/secrets/secrets.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>

namespace opca::secrets {

namespace {

bool is_alnum(char c) { return std::isalnum(static_cast<unsigned char>(c)) != 0; }
bool is_upper_or_digit(char c) { return (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9'); }
bool is_hex(char c) { return std::isxdigit(static_cast<unsigned char>(c)) != 0; }
bool is_b64url(char c) { return is_alnum(c) || c == '_' || c == '-'; }
bool is_b64(char c) { return is_alnum(c) || c == '+' || c == '/' || c == '=' || c == '_' || c == '-'; }
bool is_word(char c) { return is_alnum(c) || c == '_'; }
bool is_space(char c) { return c == ' ' || c == '\t'; }

char lower(char c) { return static_cast<char>(std::tolower(static_cast<unsigned char>(c))); }

// Length of the run of characters satisfying `pred` starting at `pos`.
template <typename Pred>
size_t run(std::string_view t, size_t pos, Pred pred) {
    size_t n = 0;
    while (pos + n < t.size() && pred(t[pos + n])) ++n;
    return n;
}

bool boundary_before(std::string_view t, size_t pos) { return pos == 0 || !is_word(t[pos - 1]); }

struct Raw {
    std::string rule;
    size_t begin;
    size_t end;
    bool high_confidence;
};

// Token rules: fixed prefix + a run of characters, at a word boundary.
struct TokenRule {
    const char* rule;
    const char* prefix;
    bool (*cls)(char);
    size_t min_len;  // characters after the prefix
    size_t max_len;  // 0 = unbounded
};

constexpr std::array kTokenRules = {
    TokenRule{"aws_access_key_id", "AKIA", is_upper_or_digit, 16, 16},
    TokenRule{"aws_access_key_id", "ASIA", is_upper_or_digit, 16, 16},
    TokenRule{"aws_access_key_id", "AGPA", is_upper_or_digit, 16, 16},
    TokenRule{"aws_access_key_id", "AIDA", is_upper_or_digit, 16, 16},
    TokenRule{"aws_access_key_id", "AROA", is_upper_or_digit, 16, 16},
    TokenRule{"aws_access_key_id", "AIPA", is_upper_or_digit, 16, 16},
    TokenRule{"aws_access_key_id", "ANPA", is_upper_or_digit, 16, 16},
    TokenRule{"aws_access_key_id", "ANVA", is_upper_or_digit, 16, 16},
    TokenRule{"github_token", "ghp_", is_alnum, 36, 0},
    TokenRule{"github_token", "gho_", is_alnum, 36, 0},
    TokenRule{"github_token", "ghu_", is_alnum, 36, 0},
    TokenRule{"github_token", "ghs_", is_alnum, 36, 0},
    TokenRule{"github_token", "ghr_", is_alnum, 36, 0},
    TokenRule{"github_token", "github_pat_", is_word, 22, 0},
    TokenRule{"gitlab_token", "glpat-", is_b64url, 20, 0},
    TokenRule{"slack_token", "xoxb-", is_b64url, 10, 0},
    TokenRule{"slack_token", "xoxa-", is_b64url, 10, 0},
    TokenRule{"slack_token", "xoxp-", is_b64url, 10, 0},
    TokenRule{"slack_token", "xoxr-", is_b64url, 10, 0},
    TokenRule{"slack_token", "xoxs-", is_b64url, 10, 0},
    TokenRule{"google_api_key", "AIza", is_b64url, 35, 0},
    TokenRule{"stripe_key", "sk_live_", is_alnum, 16, 0},
    TokenRule{"stripe_key", "rk_live_", is_alnum, 16, 0},
    TokenRule{"stripe_key", "sk_test_", is_alnum, 16, 0},
    TokenRule{"stripe_key", "rk_test_", is_alnum, 16, 0},
    TokenRule{"llm_api_key", "sk-ant-", is_b64url, 32, 0},
    TokenRule{"llm_api_key", "sk-proj-", is_b64url, 32, 0},
    TokenRule{"llm_api_key", "sk-", is_b64url, 32, 0},
    TokenRule{"opca_key", "opca_", is_hex, 64, 64},
};

void token_rules(std::string_view t, std::vector<Raw>& out) {
    for (const auto& r : kTokenRules) {
        const std::string_view prefix(r.prefix);
        for (size_t pos = t.find(prefix); pos != std::string_view::npos; pos = t.find(prefix, pos + 1)) {
            if (!boundary_before(t, pos)) continue;
            const size_t n = run(t, pos + prefix.size(), r.cls);
            if (n < r.min_len || (r.max_len && n != r.max_len)) continue;
            // The token must end at a boundary too (no longer alphanumeric run glued on).
            const size_t end = pos + prefix.size() + n;
            if (end < t.size() && is_word(t[end]) && r.cls(t[end])) continue;
            out.push_back({r.rule, pos, end, true});
        }
    }
}

void private_keys(std::string_view t, std::vector<Raw>& out) {
    constexpr std::string_view begin_marker = "-----BEGIN ";
    for (size_t pos = t.find(begin_marker); pos != std::string_view::npos; pos = t.find(begin_marker, pos + 1)) {
        const size_t header_end = t.find("-----", pos + begin_marker.size());
        if (header_end == std::string_view::npos || header_end - pos > 80) continue;
        const std::string_view label = t.substr(pos + begin_marker.size(), header_end - pos - begin_marker.size());
        if (label.find("PRIVATE KEY") == std::string_view::npos) continue;
        size_t end = t.size();
        const size_t end_marker = t.find("-----END ", header_end);
        if (end_marker != std::string_view::npos) {
            const size_t close = t.find("-----", end_marker + 9);
            end = close == std::string_view::npos ? t.size() : close + 5;
        }
        out.push_back({"private_key", pos, end, true});
    }
}

void jwts(std::string_view t, std::vector<Raw>& out) {
    for (size_t pos = t.find("eyJ"); pos != std::string_view::npos; pos = t.find("eyJ", pos + 1)) {
        if (!boundary_before(t, pos) && t[pos - 1] != '-') continue;
        size_t p = pos;
        const size_t a = run(t, p, is_b64url);
        if (a < 10 || p + a >= t.size() || t[p + a] != '.') continue;
        p += a + 1;
        if (t.substr(p, 3) != "eyJ") continue;
        const size_t b = run(t, p, is_b64url);
        if (b < 10 || p + b >= t.size() || t[p + b] != '.') continue;
        p += b + 1;
        const size_t c = run(t, p, is_b64url);
        if (c < 10) continue;
        out.push_back({"jwt", pos, p + c, true});
    }
}

bool placeholder(std::string_view v) {
    if (v.empty()) return true;
    if (v.front() == '$' || v.front() == '<' || v.front() == '{' || v.front() == '%') return true;
    if (std::all_of(v.begin(), v.end(), [&](char c) { return c == v.front(); })) return true;
    std::string l;
    for (char c : v) l += lower(c);
    for (const char* p : {"xxxx", "****", "${", "{{", "<", ">", "...", "your", "example", "placeholder", "redacted", "dummy"}) {
        if (l.find(p) != std::string::npos) return true;
    }
    return false;
}

void url_credentials(std::string_view t, std::vector<Raw>& out) {
    for (size_t pos = t.find("://"); pos != std::string_view::npos; pos = t.find("://", pos + 1)) {
        if (pos == 0 || !std::isalpha(static_cast<unsigned char>(t[pos - 1]))) continue;
        size_t p = pos + 3;
        const auto user_char = [](char c) { return !std::isspace(static_cast<unsigned char>(c)) && c != ':' && c != '@' && c != '/' && c != '"' && c != '\''; };
        const size_t u = run(t, p, user_char);
        if (u == 0 || p + u >= t.size() || t[p + u] != ':') continue;
        p += u + 1;
        const auto pw_char = [](char c) { return !std::isspace(static_cast<unsigned char>(c)) && c != '@' && c != '/' && c != '"' && c != '\''; };
        const size_t w = run(t, p, pw_char);
        if (w < 3 || p + w >= t.size() || t[p + w] != '@') continue;
        const std::string_view pw = t.substr(p, w);
        if (placeholder(pw)) continue;
        std::string lpw;
        for (char c : pw) lpw += lower(c);
        if (lpw == "password" || lpw == "pass" || lpw == "passwd" || lpw == "pwd" || lpw == "secret" || lpw == "pw") continue;
        out.push_back({"url_credentials", p, p + w, true});
    }
}

const char* const kStrongWords[] = {"password", "passwd", "pwd", "passphrase", "secret", "apikey", "accesskey",
                                    "privatekey", "clientsecret", "authkey", "credential", "signingkey", "encryptionkey",
                                    "masterkey"};

// 0: not a credential name; 1: weak ("token" alone: ML code is full of tokens); 2: strong.
int credential_strength(const std::string& key);

// Credential-ish names, after lower-casing and dropping '_', '-' and '.'.
bool credential_name(const std::string& key) { return credential_strength(key) > 0; }

int credential_strength(const std::string& key) {
    static const char* const yes[] = {"password", "passwd", "pwd", "passphrase", "secret", "token", "apikey",
                                      "accesskey", "privatekey", "clientsecret", "authkey", "credential", "signingkey",
                                      "encryptionkey", "masterkey"};
    static const char* const no[] = {"tokenizer", "tokentype", "tokens", "tokenize", "secretname", "passwordfield",
                                     "passwordlabel", "placeholder", "prompt", "hint", "path", "file", "url", "uri",
                                     "endpoint", "header", "regex", "pattern", "policy", "length", "minlength", "maxlength",
                                     "expir", "ttl", "count", "id"};
    bool hit = false;
    for (const char* y : yes) {
        if (key.find(y) != std::string::npos) hit = true;
    }
    if (!hit) return 0;
    for (const char* n : no) {
        const size_t p = key.find(n);
        if (p == std::string::npos) continue;
        // "id" only as a suffix ("tokenid"), the others anywhere.
        if (std::string_view(n) == "id" && p + 2 != key.size()) continue;
        return 0;
    }
    for (const char* w : kStrongWords) {
        if (key.find(w) != std::string::npos) return 2;
    }
    return 1;
}

bool has_digit(std::string_view v) {
    return std::any_of(v.begin(), v.end(), [](char c) { return std::isdigit(static_cast<unsigned char>(c)); });
}

bool word_like(std::string_view v) {
    return !v.empty() && std::all_of(v.begin(), v.end(), [](char c) { return is_word(c) || c == '.'; });
}

// Whether a literal assigned to a credential-ish name looks like a value rather than a label.
bool credential_value(std::string_view value, int strength) {
    if (value.size() < 6 || value.find(' ') != std::string_view::npos || placeholder(value)) return false;
    if (value.rfind("--", 0) == 0) return false;                                   // a command-line flag
    if (value.rfind("http://", 0) == 0 || value.rfind("https://", 0) == 0) return false;
    std::string n;
    for (char c : value) {
        if (c != '_' && c != '-' && c != '.') n += lower(c);
    }
    bool camel = false;
    for (size_t i = 1; i < value.size(); ++i) {
        camel |= std::islower(static_cast<unsigned char>(value[i - 1])) && std::isupper(static_cast<unsigned char>(value[i]));
    }
    const bool name_like = word_like(value) && (camel || value.find('_') != std::string_view::npos || value.find('.') != std::string_view::npos);
    if (name_like) {  // "token_embd.weight", "apiKey": names, not secrets
        for (const char* w : {"token", "password", "passwd", "secret", "apikey", "key", "credential", "auth"}) {
            if (n.find(w) != std::string::npos) return false;
        }
    }
    if (strength == 1 && (word_like(value) && !has_digit(value))) return false;  // weak name: needs a value that looks random
    if (strength == 1 && value.size() < 12) return false;
    return true;
}

bool comment_line(std::string_view line) {
    const auto first = line.find_first_not_of(" \t");
    if (first == std::string_view::npos) return false;
    const auto t = line.substr(first);
    if (t.rfind("#define", 0) == 0) return false;
    return t.rfind("//", 0) == 0 || t.rfind("/*", 0) == 0 || t.rfind("*", 0) == 0 || t.rfind("#", 0) == 0 || t.rfind("--", 0) == 0;
}

std::string normalize_key(std::string_view k) {
    std::string out;
    for (char c : k) {
        if (c == '_' || c == '-' || c == '.') continue;
        out += lower(c);
    }
    return out;
}

// The key immediately before position `end` on a line: skips quotes/brackets/space, then takes
// an identifier-like run.
std::string key_before(std::string_view line, size_t end) {
    size_t p = end;
    while (p > 0 && (is_space(line[p - 1]) || line[p - 1] == '"' || line[p - 1] == '\'' || line[p - 1] == ']' ||
                     line[p - 1] == '[' || line[p - 1] == '`')) {
        --p;
    }
    size_t q = p;
    while (q > 0 && (is_word(line[q - 1]) || line[q - 1] == '-' || line[q - 1] == '.')) --q;
    return std::string(line.substr(q, p - q));
}

// Assignment-shaped string literals: name = "value", name: "value", "name": "value",
// name := "value", name == "value", set_name("value"), name{"value"}, #define NAME "value".
void quoted_assignments(std::string_view line, size_t line_offset, std::vector<Raw>& out,
                        std::vector<std::pair<size_t, size_t>>& literals) {
    const bool comment = comment_line(line);
    size_t i = 0;
    while (i < line.size()) {
        const char q = line[i];
        if (q != '"' && q != '\'' && q != '`') {
            ++i;
            continue;
        }
        // Find the closing quote, honouring backslash escapes.
        size_t j = i + 1;
        while (j < line.size() && line[j] != q) j += line[j] == '\\' ? 2 : 1;
        if (j >= line.size()) break;  // unterminated on this line
        const size_t vb = i + 1;
        const std::string_view value = line.substr(vb, j - vb);
        literals.emplace_back(line_offset + vb, line_offset + j);

        // What precedes the literal.
        size_t p = i;
        while (p > 0 && is_space(line[p - 1])) --p;
        std::string op;
        while (p > 0 && op.size() < 2 && (line[p - 1] == '=' || line[p - 1] == ':' || line[p - 1] == '(' ||
                                          line[p - 1] == '{' || line[p - 1] == '!' || line[p - 1] == '>')) {
            op.insert(op.begin(), line[p - 1]);
            --p;
        }
        bool shaped = !op.empty() && op != "!=" && op != "=>" && op != ">" && op != "!";
        if (op == ">" || op == "=>") shaped = op == "=>";  // PHP/Ruby hash rockets
        std::string key;
        if (shaped) {
            key = key_before(line, p);
        } else {
            const auto first = line.find_first_not_of(" \t");
            if (first != std::string_view::npos && line.substr(first, 7) == "#define") {
                key = key_before(line, p);
                shaped = true;
            }
        }
        if (shaped && op == "(") {
            // A call counts only when the callee names the credential: password("..."), setApiKey("...").
            const auto dot = key.find_last_of(".:>");
            std::string callee = normalize_key(dot == std::string::npos ? key : key.substr(dot + 1));
            if (callee.rfind("set", 0) == 0) callee = callee.substr(3);
            bool exact = false;
            for (const char* w : kStrongWords) exact |= callee == w;
            for (const char* w : {"token", "authtoken", "accesstoken", "bearertoken", "dbpassword", "userpassword"}) exact |= callee == w;
            shaped = exact;
        }
        const int strength = shaped && !comment ? credential_strength(normalize_key(key)) : 0;
        if (strength > 0 && credential_value(value, strength)) {
            out.push_back({"assignment", line_offset + vb, line_offset + j, true});
        }
        i = j + 1;
    }
}

bool identifier_like(std::string_view v) {
    if (v.empty() || !(std::isalpha(static_cast<unsigned char>(v[0])) || v[0] == '_')) return false;
    return std::all_of(v.begin(), v.end(), [](char c) { return is_word(c) || c == '.'; });
}

// Unquoted values in env/YAML/INI files: KEY=value, key: value (key at the start of the line).
void bare_assignments(std::string_view line, size_t line_offset, std::vector<Raw>& out) {
    size_t p = line.find_first_not_of(" \t");
    if (p == std::string_view::npos) return;
    {
        auto t = line;
        while (!t.empty() && (t.back() == ' ' || t.back() == '\t' || t.back() == '\r')) t.remove_suffix(1);
        if (!t.empty() && (t.back() == ';' || t.back() == ',' || t.back() == '{' || t.back() == '(')) return;  // code, not config
    }
    if (comment_line(line)) return;
    if (line.substr(p, 7) == "export ") p += 7;
    else if (line.substr(p, 2) == "- ") p += 2;
    const size_t kb = p;
    while (p < line.size() && (is_word(line[p]) || line[p] == '-' || line[p] == '.')) ++p;
    if (p == kb) return;
    const std::string_view key = line.substr(kb, p - kb);
    size_t s = p;
    while (s < line.size() && is_space(line[s])) ++s;
    if (s >= line.size() || (line[s] != '=' && line[s] != ':')) return;
    const char sep = line[s];
    if (s + 1 < line.size() && (line[s + 1] == '=' || line[s + 1] == ':')) return;  // ==, ::
    const bool tight = sep == '=' && s == p && s + 1 < line.size() && !is_space(line[s + 1]);
    size_t vb = s + 1;
    while (vb < line.size() && is_space(line[vb])) ++vb;
    if (vb >= line.size() || line[vb] == '"' || line[vb] == '\'' || line[vb] == '`') return;  // quoted: other rule
    size_t ve = vb;
    while (ve < line.size() && !std::isspace(static_cast<unsigned char>(line[ve]))) ++ve;
    std::string_view value = line.substr(vb, ve - vb);
    while (!value.empty() && (value.back() == ';' || value.back() == ',')) value.remove_suffix(1);
    if (value.size() < 6 || placeholder(value)) return;
    if (value.find_first_of("()[];") != std::string_view::npos) return;  // code, not a value
    const std::string k = normalize_key(key);
    if (!credential_name(k)) return;
    std::string lv;
    for (char c : value) lv += lower(c);
    for (const char* kw : {"true", "false", "null", "none", "string", "number", "boolean", "bool", "int", "str", "bytes",
                           "any", "undefined", "optional"}) {
        if (lv == kw) return;
    }
    if (identifier_like(value) && value.find('.') != std::string_view::npos) return;  // a member access, not a value
    if (!credential_value(value, credential_strength(normalize_key(key)))) return;
    const bool upper_key = std::all_of(key.begin(), key.end(), [](char c) { return !std::islower(static_cast<unsigned char>(c)); });
    // `password = other_variable` in code is not a literal; KEY=value (env) and key: value (YAML) are.
    if (identifier_like(value) && !(sep == ':' || (tight && upper_key))) return;
    if (sep == '=' && !tight && !upper_key) return;  // `password = hunter2` in code would not compile anyway
    out.push_back({"assignment", line_offset + vb, line_offset + vb + value.size(), true});
}

double entropy_of(std::string_view s) {
    if (s.empty()) return 0;
    std::array<int, 256> counts{};
    for (unsigned char c : s) ++counts[c];
    double h = 0;
    for (int n : counts) {
        if (n == 0) continue;
        const double p = static_cast<double>(n) / static_cast<double>(s.size());
        h -= p * std::log2(p);
    }
    return h;
}

void high_entropy(std::string_view t, const std::vector<std::pair<size_t, size_t>>& literals, std::vector<Raw>& out) {
    for (const auto& [b, e] : literals) {
        const std::string_view v = t.substr(b, e - b);
        if (v.size() < 32) continue;
        // Hex strings are hashes far more often than keys; credential-named ones are caught above.
        const bool hex = std::all_of(v.begin(), v.end(), is_hex);
        const bool b64 = std::all_of(v.begin(), v.end(), is_b64);
        size_t longest = 0, cur = 0;
        for (char c : v) {
            cur = is_alnum(c) ? cur + 1 : 0;
            longest = std::max(longest, cur);
        }
        std::string lv;
        for (char c : v) lv += lower(c);
        const bool sequence = lv.find("abcdefgh") != std::string::npos || lv.find("01234567") != std::string::npos;
        // Mangled C++ symbols and base64-encoded images are random-looking but not secrets.
        bool known_data = v.rfind("_Z", 0) == 0;
        for (const char* m : {"iVBORw0KGgo", "/9j/", "R0lGOD", "UklGR", "AAAA"}) known_data |= v.rfind(m, 0) == 0;
        if (known_data) continue;
        if (!hex && b64 && longest >= 20 && !sequence && entropy_of(v) >= 4.2) {
            // Mixed classes only: a long identifier-like word is not a key.
            const bool has_digit = std::any_of(v.begin(), v.end(), [](char c) { return std::isdigit(static_cast<unsigned char>(c)); });
            const bool has_upper = std::any_of(v.begin(), v.end(), [](char c) { return std::isupper(static_cast<unsigned char>(c)); });
            const bool has_lower = std::any_of(v.begin(), v.end(), [](char c) { return std::islower(static_cast<unsigned char>(c)); });
            if (has_digit && has_upper && has_lower) out.push_back({"high_entropy", b, e, false});
        }
    }
}

}  // namespace

double entropy(std::string_view s) { return entropy_of(s); }

std::vector<Finding> scan(std::string_view text) {
    std::vector<Raw> raw;
    private_keys(text, raw);
    token_rules(text, raw);
    jwts(text, raw);
    url_credentials(text, raw);

    std::vector<std::pair<size_t, size_t>> literals;
    size_t line_start = 0;
    while (line_start <= text.size()) {
        size_t nl = text.find('\n', line_start);
        if (nl == std::string_view::npos) nl = text.size();
        const std::string_view line = text.substr(line_start, nl - line_start);
        if (line.size() <= 4096) {  // minified blobs are not worth line rules
            quoted_assignments(line, line_start, raw, literals);
            bare_assignments(line, line_start, raw);
        }
        if (nl == text.size()) break;
        line_start = nl + 1;
    }
    high_entropy(text, literals, raw);

    // Most specific first: earlier start, then high confidence, then longer.
    std::sort(raw.begin(), raw.end(), [](const Raw& a, const Raw& b) {
        if (a.begin != b.begin) return a.begin < b.begin;
        if (a.high_confidence != b.high_confidence) return a.high_confidence;
        return a.end > b.end;
    });
    std::vector<Raw> merged;
    for (auto& r : raw) {
        if (!merged.empty() && r.begin < merged.back().end) {
            auto& m = merged.back();
            if (!m.high_confidence && r.high_confidence) {  // a specific rule inside an entropy hit wins the label
                m.rule = r.rule;
                m.high_confidence = true;
            }
            m.end = std::max(m.end, r.end);
            continue;
        }
        merged.push_back(std::move(r));
    }

    std::vector<Finding> out;
    out.reserve(merged.size());
    int line = 1;
    size_t last_nl = std::string_view::npos;  // position of the newline before the current line
    size_t scanned = 0;
    for (const auto& m : merged) {
        for (; scanned < m.begin; ++scanned) {
            if (text[scanned] == '\n') {
                ++line;
                last_nl = scanned;
            }
        }
        Finding f;
        f.rule = m.rule;
        f.begin = m.begin;
        f.end = m.end;
        f.line = line;
        f.column = static_cast<int>(m.begin - (last_nl == std::string_view::npos ? 0 : last_nl + 1)) + 1;
        f.high_confidence = m.high_confidence;
        out.push_back(std::move(f));
    }
    return out;
}

std::string redact(std::string_view text, const std::vector<Finding>& findings, bool keep_lines) {
    std::string out;
    out.reserve(text.size());
    size_t pos = 0;
    for (const auto& f : findings) {
        if (f.begin < pos) continue;
        out.append(text.substr(pos, f.begin - pos));
        out += "<redacted:" + f.rule + ">";
        if (keep_lines) {
            const auto removed = text.substr(f.begin, f.end - f.begin);
            out.append(static_cast<size_t>(std::count(removed.begin(), removed.end(), '\n')), '\n');
        }
        pos = f.end;
    }
    out.append(text.substr(pos));
    return out;
}

std::string redact_all(std::string_view text, size_t* count, bool keep_lines) {
    const auto f = scan(text);
    if (count) *count = f.size();
    return f.empty() ? std::string(text) : redact(text, f, keep_lines);
}

}  // namespace opca::secrets
