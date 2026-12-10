#pragma once
// Model triage: for each finding (most severe first, up to llm.max_findings) the chat model sees
// the code around it and answers, through a grammar that only admits the expected JSON object,
// whether it is a real problem, how severe, why, and a patch. A patch is kept only if it touches the
// finding's file alone and `git apply --check` accepts it against the reviewed code.

#include "opca/review/config.hpp"
#include "opca/review/finding.hpp"

#include <map>
#include <string>
#include <vector>

namespace opca::review {

// The GBNF grammar the model's answer must follow.
const std::string& triage_grammar();

// The chat messages for one finding (exposed for tests).
std::string triage_prompt(const Finding& f, const std::string& content, int context_lines);

// Parses the model's JSON answer into `t` (done = true) or explains why it cannot.
bool parse_triage(const std::string& answer, Triage& t);

class Triager {
public:
    Triager(const Config::Llm& llm, const Config::Analyzers& analyzers);
    bool enabled() const { return !llm_.url.empty(); }

    // Triage findings in place. `contents`: file path -> source; `dir`: the job directory (for
    // git apply --check).
    void run(std::vector<Finding>& findings, const std::map<std::string, std::string>& contents, const std::string& dir) const;

    // Whether `patch` changes only `file` and applies cleanly in `dir`.
    bool patch_applies(const std::string& patch, const std::string& file, const std::string& dir) const;

private:
    void triage_one(Finding& f, const std::string& content, const std::string& dir) const;

    const Config::Llm& llm_;
    const Config::Analyzers& analyzers_;
    std::string key_;
};

}  // namespace opca::review
