#include "opca/bench/report.hpp"

#include <cmath>
#include <cstdio>
#include <sstream>

namespace opca::bench {

void SampleSet::add(Sample s) {
    std::lock_guard<std::mutex> lk(mu_);
    samples_.push_back(std::move(s));
}

std::vector<Sample> SampleSet::samples() const {
    std::lock_guard<std::mutex> lk(mu_);
    return samples_;
}

size_t SampleSet::size() const {
    std::lock_guard<std::mutex> lk(mu_);
    return samples_.size();
}

namespace {

double round2(double v) { return std::isfinite(v) ? std::round(v * 100.0) / 100.0 : 0.0; }

std::vector<double> pick(const std::vector<Sample>& samples, double Sample::*field, bool (*keep)(const Sample&)) {
    std::vector<double> out;
    for (const auto& s : samples) {
        if (s.ok && keep(s)) out.push_back(s.*field);
    }
    return out;
}

bool any(const Sample&) { return true; }
bool decoded(const Sample& s) { return s.tokens > 1 && s.decode_tps > 0; }
bool streamed(const Sample& s) { return s.server_first_write_ms > 0; }

}  // namespace

nlohmann::json summary_json(const stats::Summary& s) {
    return {{"n", s.n},       {"min", round2(s.min)}, {"mean", round2(s.mean)}, {"p50", round2(s.p50)},
            {"p90", round2(s.p90)}, {"p95", round2(s.p95)}, {"p99", round2(s.p99)}, {"max", round2(s.max)}};
}

nlohmann::json describe(const std::vector<Sample>& samples, double wall_seconds) {
    size_t ok = 0, truncated = 0, shrunk = 0;
    long long tokens = 0, prompt = 0, cached = 0;
    std::vector<double> token_counts;
    nlohmann::json errors = nlohmann::json::object();
    for (const auto& s : samples) {
        if (!s.ok) {
            const std::string key = std::to_string(s.status) + " " + s.error.substr(0, 80);
            errors[key] = errors.value(key, 0) + 1;
            continue;
        }
        ++ok;
        tokens += s.tokens;
        prompt += s.prompt_tokens;
        cached += s.cached_tokens;
        if (s.truncated) ++truncated;
        if (s.shrunk) ++shrunk;
        token_counts.push_back(s.tokens);
    }
    nlohmann::json j = {
        {"requests", samples.size()},
        {"ok", ok},
        {"errors", errors},
        {"ttft_ms", summary_json(stats::summarize(pick(samples, &Sample::ttft_ms, any)))},
        {"total_ms", summary_json(stats::summarize(pick(samples, &Sample::total_ms, any)))},
        {"server_ttft_ms", summary_json(stats::summarize(pick(samples, &Sample::server_ttft_ms, any)))},
        {"server_queue_ms", summary_json(stats::summarize(pick(samples, &Sample::server_queue_ms, any)))},
        {"server_pre_ms", summary_json(stats::summarize(pick(samples, &Sample::server_pre_ms, any)))},
        {"server_first_write_ms", summary_json(stats::summarize(pick(samples, &Sample::server_first_write_ms, streamed)))},
        {"outside_server_ms", summary_json(stats::summarize(pick(samples, &Sample::outside_server_ms, streamed)))},
        {"decode_tokens_per_s", summary_json(stats::summarize(pick(samples, &Sample::decode_tps, decoded)))},
        {"tokens_per_request", summary_json(stats::summarize(token_counts))},
        {"prompt_tokens_total", prompt},
        {"cached_prompt_tokens_total", cached},
        {"cached_fraction", prompt > 0 ? round2(static_cast<double>(cached) / static_cast<double>(prompt)) : 0.0},
        {"prompts_truncated", truncated},
        {"prompts_shrunk", shrunk},
        {"generated_tokens_total", tokens},
        {"wall_seconds", round2(wall_seconds)},
        {"aggregate_tokens_per_s", wall_seconds > 0 ? round2(static_cast<double>(tokens) / wall_seconds) : 0.0},
    };
    return j;
}

std::vector<TargetCheck> check_targets(const std::vector<Sample>& fim, const std::vector<Sample>& chat, const Targets& t) {
    std::vector<TargetCheck> out;
    {
        TargetCheck c{"inline completion TTFT p95 (ms)", "<=", t.ttft_p95_ms};
        const auto v = pick(fim, &Sample::ttft_ms, any);
        c.n = v.size();
        if (!v.empty()) {
            c.evaluated = true;
            c.measured = round2(stats::percentile(v, 95));
            c.pass = c.measured <= c.target;
        }
        out.push_back(c);
    }
    {
        TargetCheck c{"inline completion total p95, <= " + std::to_string(t.fim_max_tokens) + " tokens (ms)", "<=",
                      t.fim_total_p95_ms};
        std::vector<double> v;
        for (const auto& s : fim) {
            if (s.ok && s.n_predict <= t.fim_max_tokens) v.push_back(s.total_ms);
        }
        c.n = v.size();
        if (!v.empty()) {
            c.evaluated = true;
            c.measured = round2(stats::percentile(v, 95));
            c.pass = c.measured <= c.target;
        }
        out.push_back(c);
    }
    {
        char name[96];
        std::snprintf(name, sizeof name, "chat decode tokens/s per stream, p%.0f", t.chat_tps_percentile);
        TargetCheck c{name, ">=", t.chat_tps};
        const auto v = pick(chat, &Sample::decode_tps, decoded);
        c.n = v.size();
        if (!v.empty()) {
            c.evaluated = true;
            c.measured = round2(stats::percentile(v, t.chat_tps_percentile));
            c.pass = c.measured >= c.target;
        }
        out.push_back(c);
    }
    return out;
}

nlohmann::json targets_json(const std::vector<TargetCheck>& checks) {
    nlohmann::json arr = nlohmann::json::array();
    for (const auto& c : checks) {
        arr.push_back({{"name", c.name},
                       {"comparator", c.comparator},
                       {"target", c.target},
                       {"measured", c.evaluated ? nlohmann::json(c.measured) : nlohmann::json(nullptr)},
                       {"samples", c.n},
                       {"result", !c.evaluated ? "not measured" : c.pass ? "pass" : "FAIL"}});
    }
    return arr;
}

std::string format_text(const nlohmann::json& report) {
    std::ostringstream o;
    char line[256];
    auto dist = [&](const char* label, const nlohmann::json& d) {
        if (d.value("n", 0) == 0) return;
        std::snprintf(line, sizeof line, "  %-24s p50 %8.1f  p90 %8.1f  p95 %8.1f  p99 %8.1f  max %8.1f  (n=%d)\n", label,
                      d.value("p50", 0.0), d.value("p90", 0.0), d.value("p95", 0.0), d.value("p99", 0.0),
                      d.value("max", 0.0), d.value("n", 0));
        o << line;
    };
    for (const char* section : {"fim", "chat", "embed"}) {
        if (!report.contains(section)) continue;
        const auto& s = report.at(section);
        std::snprintf(line, sizeof line,
                      "%s: %d requests, %d ok, cached prompt fraction %.2f, %d prompts cut to limits, %d shrunk "
                      "for a cold slot\n",
                      section, s.value("requests", 0), s.value("ok", 0), s.value("cached_fraction", 0.0),
                      s.value("prompts_truncated", 0), s.value("prompts_shrunk", 0));
        o << line;
        dist("ttft ms", s.at("ttft_ms"));
        dist("total ms", s.at("total_ms"));
        dist("server ttft ms", s.at("server_ttft_ms"));
        dist("server queue ms", s.at("server_queue_ms"));
        if (s.contains("server_pre_ms")) dist("server pre-queue ms", s.at("server_pre_ms"));
        if (s.contains("server_first_write_ms")) dist("server 1st write ms", s.at("server_first_write_ms"));
        if (s.contains("outside_server_ms")) dist("outside server ms", s.at("outside_server_ms"));
        dist("tokens/request", s.at("tokens_per_request"));
        dist("decode tok/s/stream", s.at("decode_tokens_per_s"));
        std::snprintf(line, sizeof line, "  aggregate %.1f tokens/s over %.1f s\n", s.value("aggregate_tokens_per_s", 0.0),
                      s.value("wall_seconds", 0.0));
        o << line;
        if (!s.at("errors").empty()) o << "  errors: " << s.at("errors").dump() << "\n";
    }
    if (report.contains("targets")) {
        o << "targets:\n";
        for (const auto& t : report.at("targets")) {
            const std::string measured = t.at("measured").is_null() ? "-" : t.at("measured").dump();
            std::snprintf(line, sizeof line, "  %-52s %s %-8s measured %-10s %s\n", t.value("name", "").c_str(),
                          t.value("comparator", "").c_str(), t.at("target").dump().c_str(), measured.c_str(),
                          t.value("result", "").c_str());
            o << line;
        }
    }
    return o.str();
}

}  // namespace opca::bench
