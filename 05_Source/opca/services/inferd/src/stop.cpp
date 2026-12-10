#include "opca/inferd/stop.hpp"

#include <algorithm>

namespace opca::inferd {
namespace {

bool is_blank(char c) { return c == ' ' || c == '\t'; }

}  // namespace

StopController::StopController(StopRules rules) : rules_(std::move(rules)) {
    rules_.stop_strings.erase(std::remove(rules_.stop_strings.begin(), rules_.stop_strings.end(), std::string()),
                              rules_.stop_strings.end());
}

size_t StopController::stop_string_holdback() const {
    // Longest suffix of pending_ that is a proper prefix of some stop string.
    size_t hold = 0;
    for (const auto& s : rules_.stop_strings) {
        const size_t max_len = std::min(s.size() - 1, pending_.size());
        for (size_t len = max_len; len > hold; --len) {
            if (pending_.compare(pending_.size() - len, len, s, 0, len) == 0) {
                hold = len;
                break;
            }
        }
    }
    return hold;
}

StopController::Result StopController::feed(std::string_view text, Clock::time_point now,
                                            Clock::time_point generation_start) {
    Result r;
    const size_t old_size = pending_.size();
    pending_.append(text);

    // 1. Stop strings: cut at the earliest match.
    size_t cut = std::string::npos;
    for (const auto& s : rules_.stop_strings) {
        // A match may begin in previously held-back text.
        const size_t from = old_size >= s.size() ? old_size - s.size() + 1 : 0;
        const size_t pos = pending_.find(s, from);
        if (pos != std::string::npos && pos < cut) cut = pos;
    }
    if (cut != std::string::npos) {
        pending_.resize(cut);
        r.stop = true;
        r.reason = "word";
    }

    // 2. Indentation: examine every line that starts inside pending_ (after a '\n').
    size_t indent_hold = std::string::npos;  // where held-back text starts because of an undecided line
    if (rules_.n_indent > 0) {
        size_t nl = pending_.find('\n');
        while (nl != std::string::npos) {
            size_t p = nl + 1;
            int width = 0;
            while (p < pending_.size() && is_blank(pending_[p])) {
                ++width;
                ++p;
            }
            if (p >= pending_.size()) {           // line has no visible character yet: undecided
                if (!r.stop) indent_hold = nl;
                break;
            }
            if (pending_[p] != '\n' && width < rules_.n_indent) {  // dedented line ends the completion
                pending_.resize(nl);
                r.stop = true;
                r.reason = "indent";
                indent_hold = std::string::npos;
                break;
            }
            nl = pending_.find('\n', p);
        }
    }

    if (pending_.find('\n') != std::string::npos) seen_newline_ = true;

    // 3. Time cap: only at a line break, so a completion never ends mid-line.
    if (!r.stop && rules_.t_max_predict_ms > 0 && seen_newline_) {
        const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(now - generation_start).count();
        if (elapsed > rules_.t_max_predict_ms) {
            const size_t last_nl = pending_.rfind('\n');
            if (last_nl != std::string::npos) {
                pending_.resize(last_nl);
                r.stop = true;
                r.reason = "time";
                indent_hold = std::string::npos;
            }
        }
    }

    if (r.stop) {
        r.emit = std::move(pending_);
        pending_.clear();
        return r;
    }
    size_t safe = pending_.size() - stop_string_holdback();
    if (indent_hold != std::string::npos) safe = std::min(safe, indent_hold);
    r.emit = pending_.substr(0, safe);
    pending_.erase(0, safe);
    return r;
}

std::string StopController::flush() {
    std::string out = std::move(pending_);
    pending_.clear();
    // An undecided trailing line (newline + whitespace only) carries no code: drop it.
    if (rules_.n_indent > 0) {
        const size_t nl = out.rfind('\n');
        if (nl != std::string::npos &&
            std::all_of(out.begin() + static_cast<std::ptrdiff_t>(nl) + 1, out.end(), is_blank)) {
            out.resize(nl);
        }
    }
    return out;
}

}  // namespace opca::inferd
