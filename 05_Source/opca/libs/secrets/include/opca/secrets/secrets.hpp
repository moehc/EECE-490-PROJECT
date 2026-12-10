#pragma once
// Secret detection for source code, shared by the context engine (redaction before anything is
// embedded or stored, threat E8) and the review service (hardcoded-secret findings, M5).
//
// Hand-written matchers, no regex engine: linear time on any input, no catastrophic backtracking.
// Rules (id: what it matches):
//   private_key        -----BEGIN ... PRIVATE KEY----- blocks (to the END line, or the end of input)
//   aws_access_key_id  AKIA/ASIA/AGPA/AIDA/AROA/AIPA/ANPA/ANVA + 16 upper-case letters or digits
//   github_token       ghp_/gho_/ghu_/ghs_/ghr_ + 36+ alphanumerics, github_pat_ + 22+ [A-Za-z0-9_]
//   gitlab_token       glpat- + 20+ [A-Za-z0-9_-]
//   slack_token        xoxb-/xoxa-/xoxp-/xoxr-/xoxs- + 10+ [A-Za-z0-9-]
//   google_api_key     AIza + 35 [A-Za-z0-9_-]
//   stripe_key         sk_live_/rk_live_/sk_test_/rk_test_ + 16+ alphanumerics
//   llm_api_key        sk-ant-... and sk-/sk-proj- + 32+ [A-Za-z0-9_-] (OpenAI-style)
//   opca_key           opca_ + 64 hex digits (this project's own API keys)
//   jwt                three base64url segments, the first two starting with eyJ
//   url_credentials    the password in scheme://user:password@host
//   assignment         a string literal of 6+ characters assigned to a name that says it is a
//                      credential (password, passwd, pwd, secret, token, api_key, apikey,
//                      access_key, private_key, client_secret, auth_key, credentials), in
//                      C/C++/Java/JS/Python/shell/YAML/JSON/TOML/INI shapes; placeholders
//                      (empty, "changeme"-style words are kept, "${VAR}", "<...>", "xxxx", "****",
//                      environment lookups) are skipped
//   high_entropy       a quoted string of 32+ characters from a base64/hex alphabet with Shannon
//                      entropy >= 4.2 bits/char (base64) or >= 3.0 (hex, 40+ chars)

#include <string>
#include <string_view>
#include <vector>

namespace opca::secrets {

struct Finding {
    std::string rule;
    size_t begin = 0;  // byte offsets of the secret value itself (what gets redacted)
    size_t end = 0;
    int line = 0;      // 1-based line of `begin`
    int column = 0;    // 1-based byte column of `begin`
    bool high_confidence = true;  // false for high_entropy (likely, not certain)
};

// Findings sorted by position; overlapping matches are merged into the earliest/most specific.
std::vector<Finding> scan(std::string_view text);

// Replaces every finding's bytes with "<redacted:RULE>". keep_lines: the newlines inside a redacted
// span are kept after the marker, so line numbers after it do not move (private key blocks).
std::string redact(std::string_view text, const std::vector<Finding>& findings, bool keep_lines = false);

// Convenience: scan + redact. `count` (optional) receives the number of findings.
std::string redact_all(std::string_view text, size_t* count = nullptr, bool keep_lines = false);

// Shannon entropy in bits per character.
double entropy(std::string_view s);

}  // namespace opca::secrets
