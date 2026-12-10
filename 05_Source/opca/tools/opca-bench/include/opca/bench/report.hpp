#pragma once
// Benchmark samples, their summaries and the check against the performance targets.

#include "opca/common/stats.hpp"

#include <nlohmann/json.hpp>

#include <mutex>
#include <string>
#include <vector>

namespace opca::bench {

// One request as measured by the client.
struct Sample {
    bool ok = false;
    int status = 0;
    std::string error;
    int n_predict = 0;          // requested max tokens
    double ttft_ms = 0;         // request sent -> first streamed event (first token)
    double total_ms = 0;        // request sent -> final event
    int tokens = 0;             // generated tokens (server-reported)
    int prompt_tokens = 0;
    int cached_tokens = 0;
    double decode_tps = 0;      // tokens/s after the first token, as timed by the server
    double server_ttft_ms = 0;  // server-reported, excludes network
    double server_queue_ms = 0;
    double server_pre_ms = 0;          // server: request handler start -> queued
    double server_first_write_ms = 0;  // server: request handler start -> first event written
    double outside_server_ms = 0;      // ttft_ms - server_first_write_ms: network, HTTP read, scheduling
    bool truncated = false;     // server cut the prompt to its section limits
    bool shrunk = false;        // server shrank the prompt for a cold slot
};

// Thread-safe collection of samples for one kind of request.
class SampleSet {
public:
    void add(Sample s);
    std::vector<Sample> samples() const;
    size_t size() const;

private:
    mutable std::mutex mu_;
    std::vector<Sample> samples_;
};

struct Targets {
    double ttft_p95_ms = 150;      // inline completion: time to first token, 95th percentile
    double fim_total_p95_ms = 500; // inline completion of up to fim_max_tokens tokens, 95th percentile
    int fim_max_tokens = 64;
    double chat_tps = 20;          // chat decode rate per stream...
    double chat_tps_percentile = 10;  // ...for at least (100 - this)% of streams
};

struct TargetCheck {
    std::string name;
    std::string comparator;  // "<=" or ">="
    double target = 0;
    double measured = 0;
    size_t n = 0;            // samples the figure is based on
    bool evaluated = false;  // false when there were no samples
    bool pass = false;
};

nlohmann::json summary_json(const stats::Summary& s);
// Summary of one sample set: counts, errors, latency/ttft/tokens/decode-rate distributions.
nlohmann::json describe(const std::vector<Sample>& samples, double wall_seconds);
std::vector<TargetCheck> check_targets(const std::vector<Sample>& fim, const std::vector<Sample>& chat, const Targets& t);
nlohmann::json targets_json(const std::vector<TargetCheck>& checks);
// Human-readable table for the terminal.
std::string format_text(const nlohmann::json& report);

}  // namespace opca::bench
