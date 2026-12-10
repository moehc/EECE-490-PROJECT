#pragma once
// Decides what generated text may be streamed and when generation stops for text-level reasons:
//   - stop strings ("word"): text up to the first match is emitted, the rest dropped; text that
//     could still turn into a stop string is held back until it cannot.
//   - indentation ("indent", FIM): once a new line starts with less indentation than n_indent,
//     generation stops and that line is dropped. A line's leading whitespace is held back until
//     its first visible character shows whether the line survives.
//   - time cap ("time", FIM): after t_max_predict_ms of generation, stop at the next line break.
// Token-level stops (end-of-generation token, n_predict, context full) are handled by the engine.

#include <chrono>
#include <string>
#include <string_view>
#include <vector>

namespace opca::inferd {

struct StopRules {
    std::vector<std::string> stop_strings;
    int n_indent = 0;           // 0 disables the indentation rule
    int t_max_predict_ms = 0;   // 0 disables the time cap
};

class StopController {
public:
    using Clock = std::chrono::steady_clock;

    explicit StopController(StopRules rules = {});

    struct Result {
        std::string emit;   // text that can be sent to the client now
        bool stop = false;  // generation must end
        std::string reason; // "word", "indent" or "time" when stop is true
    };

    // generation_start: when the first token was produced (for the time cap).
    Result feed(std::string_view text, Clock::time_point now, Clock::time_point generation_start);

    // End of generation for a token-level reason: returns the held-back text that is safe to emit.
    std::string flush();

private:
    size_t stop_string_holdback() const;
    StopRules rules_;
    std::string pending_;          // generated but not yet emitted
    bool seen_newline_ = false;    // any '\n' generated so far (time cap stops only at line breaks)
};

}  // namespace opca::inferd
