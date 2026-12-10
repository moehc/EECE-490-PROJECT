// opca-bench: measures inline-completion and chat latency/throughput of opca-inferd (or any
// llama.cpp-compatible server) and checks the results against the performance targets.

#include "opca/bench/client.hpp"
#include "opca/bench/corpus.hpp"
#include "opca/bench/report.hpp"

#include <atomic>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace opca::bench;
using json = nlohmann::json;
using Clock = std::chrono::steady_clock;

struct Options {
    Endpoint ep;
    std::string mode = "fim";          // fim | chat | mixed | embed
    std::string fim_endpoint = "infill";  // infill | completions
    int concurrency = 1;
    int requests = 50;                 // per worker (fim: keystrokes per developer)
    int warmup = 3;                    // per worker, not recorded
    int n_predict = -1;                // default: 64 for fim, 256 for chat
    bool ignore_eos = false;           // force full-length generations
    bool ignore_eos_set = false;
    int typing_interval_ms = 250;
    double burst_s = 0;                // >0 with pause_s: type for burst_s seconds, then pause
    double pause_s = 0;
    int extra_chunks = 2;
    int duration_s = 60;               // mixed
    int chat_interval_s = 30;          // mixed: each developer asks a chat question this often
    int embed_batch = 16;
    std::string corpus_dir;
    std::string report_path;
    bool assert_targets = false;
    int wait_s = 600;
    uint64_t seed = 1;
    Targets targets;
};

void usage() {
    std::fputs(
        "usage: opca-bench [options]\n"
        "  --url URL                 server (default http://127.0.0.1:8081)\n"
        "  --api-key KEY | --api-key-file PATH\n"
        "  --ca-file PATH            CA for https; --insecure skips verification\n"
        "  --client-cert PATH --client-key PATH   mTLS\n"
        "  --mode fim|chat|mixed|embed            (default fim)\n"
        "  --fim-endpoint infill|completions      (default infill)\n"
        "  --concurrency N           developers (fim, mixed) or parallel streams (chat, embed); default 1\n"
        "  --requests N              requests per worker (default 50)\n"
        "  --warmup N                unrecorded requests per worker first (default 3)\n"
        "  --n-predict N             max tokens (default 64 fim, 256 chat)\n"
        "  --ignore-eos / --no-ignore-eos   full-length generations (default: off for fim, on for chat)\n"
        "  --typing-interval-ms N    pause between keystroke requests (default 250)\n"
        "  --burst-s X --pause-s Y   developers type for X s, then pause Y s (staggered); default: nonstop\n"
        "  --extra-chunks N          other files sent as repository context (default 2)\n"
        "  --duration-s N            mixed mode run time (default 60)\n"
        "  --chat-interval-s N       mixed mode: seconds between chat questions per developer (default 30)\n"
        "  --embed-batch N           inputs per embeddings request (default 16)\n"
        "  --corpus DIR              source files to type through (default: built-in)\n"
        "  --report PATH             write the JSON report\n"
        "  --assert-targets          exit 3 if a measured target is missed\n"
        "  --ttft-target-ms X --fim-target-ms X --chat-tps-target X   override targets (150, 500, 20)\n"
        "  --wait-s N                wait up to N s for /health (default 600)\n"
        "  --seed N\n",
        stderr);
}

bool parse(int argc, char** argv, Options& o) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("missing value for " + a);
            return argv[++i];
        };
        if (a == "--url") o.ep.url = next();
        else if (a == "--api-key") o.ep.api_key = next();
        else if (a == "--api-key-file") {
            std::ifstream in(next());
            if (!std::getline(in, o.ep.api_key)) throw std::runtime_error("cannot read the API key file");
        } else if (a == "--ca-file") o.ep.ca_file = next();
        else if (a == "--insecure") o.ep.insecure = true;
        else if (a == "--client-cert") o.ep.client_cert = next();
        else if (a == "--client-key") o.ep.client_key = next();
        else if (a == "--mode") o.mode = next();
        else if (a == "--fim-endpoint") o.fim_endpoint = next();
        else if (a == "--concurrency") o.concurrency = std::stoi(next());
        else if (a == "--requests") o.requests = std::stoi(next());
        else if (a == "--warmup") o.warmup = std::stoi(next());
        else if (a == "--n-predict") o.n_predict = std::stoi(next());
        else if (a == "--ignore-eos") { o.ignore_eos = true; o.ignore_eos_set = true; }
        else if (a == "--no-ignore-eos") { o.ignore_eos = false; o.ignore_eos_set = true; }
        else if (a == "--typing-interval-ms") o.typing_interval_ms = std::stoi(next());
        else if (a == "--burst-s") o.burst_s = std::stod(next());
        else if (a == "--pause-s") o.pause_s = std::stod(next());
        else if (a == "--extra-chunks") o.extra_chunks = std::stoi(next());
        else if (a == "--duration-s") o.duration_s = std::stoi(next());
        else if (a == "--chat-interval-s") o.chat_interval_s = std::stoi(next());
        else if (a == "--embed-batch") o.embed_batch = std::stoi(next());
        else if (a == "--corpus") o.corpus_dir = next();
        else if (a == "--report") o.report_path = next();
        else if (a == "--assert-targets") o.assert_targets = true;
        else if (a == "--ttft-target-ms") o.targets.ttft_p95_ms = std::stod(next());
        else if (a == "--fim-target-ms") o.targets.fim_total_p95_ms = std::stod(next());
        else if (a == "--chat-tps-target") o.targets.chat_tps = std::stod(next());
        else if (a == "--wait-s") o.wait_s = std::stoi(next());
        else if (a == "--seed") o.seed = std::stoull(next());
        else if (a == "--help" || a == "-h") return false;
        else throw std::runtime_error("unknown option " + a);
    }
    if (o.mode != "fim" && o.mode != "chat" && o.mode != "mixed" && o.mode != "embed") {
        throw std::runtime_error("--mode must be fim, chat, mixed or embed");
    }
    if (o.fim_endpoint != "infill" && o.fim_endpoint != "completions") {
        throw std::runtime_error("--fim-endpoint must be infill or completions");
    }
    if (o.concurrency < 1 || o.requests < 1 || o.warmup < 0) throw std::runtime_error("bad --concurrency/--requests/--warmup");
    return true;
}

const std::vector<std::string>& chat_prompts() {
    static const std::vector<std::string> prompts = {
        "Write a C++20 function that parses an ISO-8601 date string into std::chrono::year_month_day and explain the edge cases.",
        "Explain how a token bucket rate limiter works and write one in Go with a test.",
        "Review this design: a REST API that returns every row of a 10 million row table in one response. Suggest fixes.",
        "Write a Python script that finds duplicate files in a directory tree by content hash, with progress output.",
        "What is the difference between std::shared_ptr and std::unique_ptr? Give examples of when to use each.",
        "Write a TypeScript function that retries an async call with exponential backoff and jitter, with unit tests.",
    };
    return prompts;
}

// Repository context: the start of other files, as an editor plugin would send.
std::vector<std::pair<std::string, std::string>> extra_context(const std::vector<SourceFile>& files, size_t self, int n) {
    std::vector<std::pair<std::string, std::string>> out;
    for (size_t k = 1; k < files.size() && static_cast<int>(out.size()) < n; ++k) {
        const auto& f = files[(self + k) % files.size()];
        out.emplace_back(f.name, f.text.substr(0, 1500));
    }
    return out;
}

// One developer typing through a file; returns when `keep_going` turns false or positions run out.
void type_through(Client& client, const Options& o, const std::vector<SourceFile>& files, size_t dev, int requests,
                  SampleSet& out, const std::atomic<bool>* keep_going) {
    const size_t fi = dev % files.size();
    const auto& f = files[fi];
    const size_t start = typing_start(f.text, o.seed * 7919 + dev);
    // Timed runs (keep_going) type through the rest of the file and start over at the end.
    const size_t wanted = keep_going ? f.text.size() : static_cast<size_t>(requests + o.warmup);
    auto positions = typing_positions(f.text, start, wanted);
    if (positions.empty()) positions.push_back(start);
    const auto extra = extra_context(files, fi, o.extra_chunks);
    const int n_predict = o.n_predict > 0 ? o.n_predict : 64;
    const double cycle = o.burst_s + o.pause_s;
    const bool bursts = o.burst_s > 0 && o.pause_s > 0;
    // Developers start at different points of the cycle, so they do not all pause together.
    const double offset = bursts ? cycle * static_cast<double>(dev) / std::max(1, o.concurrency) : 0;
    const auto t0 = Clock::now();
    for (int i = 0; keep_going ? keep_going->load() : i < requests + o.warmup; ++i) {
        while (bursts && (!keep_going || keep_going->load())) {
            const double t = std::chrono::duration<double>(Clock::now() - t0).count() + offset;
            const double phase = std::fmod(t, cycle);
            if (phase < o.burst_s) break;
            std::this_thread::sleep_for(std::chrono::duration<double>(std::min(0.1, cycle - phase)));
        }
        if (keep_going && !keep_going->load()) break;
        const size_t pos = positions[static_cast<size_t>(i) % positions.size()];
        FimCase c{f.name, f.text.substr(0, pos), f.text.substr(pos), extra, line_indent(f.text, pos)};
        Sample s = o.fim_endpoint == "infill" ? client.infill(c, n_predict, o.ignore_eos)
                                              : client.fim_completion(c, n_predict, o.ignore_eos);
        if (i >= o.warmup) out.add(std::move(s));
        std::this_thread::sleep_for(std::chrono::milliseconds(o.typing_interval_ms));
    }
}

int run(const Options& o) {
    std::vector<SourceFile> files = o.corpus_dir.empty() ? builtin_corpus() : load_corpus(o.corpus_dir);
    {
        Client probe(o.ep);
        std::string detail;
        if (!probe.wait_ready(o.wait_s, detail)) {
            std::fprintf(stderr, "server not ready at %s: %s\n", o.ep.url.c_str(), detail.c_str());
            return 2;
        }
    }
    SampleSet fim, chat, embed;
    const auto t0 = Clock::now();
    std::vector<std::thread> workers;
    std::atomic<bool> keep_going{true};
    const bool chat_ignore_eos = o.ignore_eos_set ? o.ignore_eos : true;

    if (o.mode == "fim") {
        for (int d = 0; d < o.concurrency; ++d) {
            workers.emplace_back([&, d] {
                Client c(o.ep);
                type_through(c, o, files, static_cast<size_t>(d), o.requests, fim, nullptr);
            });
        }
    } else if (o.mode == "chat") {
        for (int w = 0; w < o.concurrency; ++w) {
            workers.emplace_back([&, w] {
                Client c(o.ep);
                const int n_predict = o.n_predict > 0 ? o.n_predict : 256;
                for (int i = 0; i < o.requests + o.warmup; ++i) {
                    const auto& p = chat_prompts()[static_cast<size_t>(w + i) % chat_prompts().size()];
                    Sample s = c.chat(p, n_predict, chat_ignore_eos);
                    if (i >= o.warmup) chat.add(std::move(s));
                }
            });
        }
    } else if (o.mode == "mixed") {
        for (int d = 0; d < o.concurrency; ++d) {
            workers.emplace_back([&, d] {
                Client c(o.ep);
                type_through(c, o, files, static_cast<size_t>(d), 0, fim, &keep_going);
            });
            workers.emplace_back([&, d] {
                Client c(o.ep);
                std::mt19937_64 rng(o.seed * 104729 + static_cast<uint64_t>(d));
                std::uniform_int_distribution<int> jitter(0, std::max(1, o.chat_interval_s) * 1000);
                const int n_predict = 256;  // --n-predict applies to the completions in mixed mode
                int i = 0;
                while (keep_going.load()) {
                    const auto wake = Clock::now() + std::chrono::milliseconds(jitter(rng));
                    while (keep_going.load() && Clock::now() < wake) std::this_thread::sleep_for(std::chrono::milliseconds(100));
                    if (!keep_going.load()) break;
                    chat.add(c.chat(chat_prompts()[static_cast<size_t>(d + i++) % chat_prompts().size()], n_predict,
                                    chat_ignore_eos));
                }
            });
        }
        std::this_thread::sleep_for(std::chrono::seconds(o.duration_s));
        keep_going.store(false);
    } else {  // embed
        for (int w = 0; w < o.concurrency; ++w) {
            workers.emplace_back([&, w] {
                Client c(o.ep);
                for (int i = 0; i < o.requests + o.warmup; ++i) {
                    std::vector<std::string> inputs;
                    for (int k = 0; k < o.embed_batch; ++k) {
                        const auto& f = files[static_cast<size_t>(w + i + k) % files.size()];
                        const size_t off = (static_cast<size_t>(i * 389 + k * 97)) % std::max<size_t>(1, f.text.size() / 2);
                        inputs.push_back(f.text.substr(off, 400));
                    }
                    Sample s = c.embed(inputs);
                    if (i >= o.warmup) embed.add(std::move(s));
                }
            });
        }
    }
    for (auto& t : workers) t.join();
    const double wall = std::chrono::duration<double>(Clock::now() - t0).count();

    json report = {{"tool", "opca-bench"},
                   {"timestamp", static_cast<int64_t>(std::time(nullptr))},
                   {"url", o.ep.url},
                   {"mode", o.mode},
                   {"settings",
                    {{"concurrency", o.concurrency},
                     {"requests_per_worker", o.requests},
                     {"warmup_per_worker", o.warmup},
                     {"n_predict", o.n_predict},
                     {"ignore_eos", o.ignore_eos},
                     {"fim_endpoint", o.fim_endpoint},
                     {"typing_interval_ms", o.typing_interval_ms},
                     {"burst_s", o.burst_s},
                     {"pause_s", o.pause_s},
                     {"extra_chunks", o.extra_chunks},
                     {"duration_s", o.mode == "mixed" ? o.duration_s : 0},
                     {"corpus", o.corpus_dir.empty() ? "built-in" : o.corpus_dir}}}};
    {
        Client c(o.ep);
        auto [status, body] = c.get("/v1/models");
        json models = json::parse(body, nullptr, false);
        if (status == 200 && !models.is_discarded()) report["server_models"] = models.value("data", json::array());
    }
    const auto fim_s = fim.samples();
    const auto chat_s = chat.samples();
    if (!fim_s.empty()) report["fim"] = describe(fim_s, wall);
    if (!chat_s.empty()) report["chat"] = describe(chat_s, wall);
    if (embed.size() > 0) report["embed"] = describe(embed.samples(), wall);
    const auto checks = check_targets(fim_s, chat_s, o.targets);
    report["targets"] = targets_json(checks);

    std::fputs(format_text(report).c_str(), stdout);
    if (!o.report_path.empty()) {
        std::ofstream out(o.report_path);
        out << report.dump(2) << "\n";
        if (!out) {
            std::fprintf(stderr, "cannot write %s\n", o.report_path.c_str());
            return 1;
        }
    }
    size_t failures = 0;
    for (const auto& s : {fim_s, chat_s}) {
        for (const auto& x : s) failures += x.ok ? 0 : 1;
    }
    if (failures > 0) std::fprintf(stderr, "%zu requests failed\n", failures);
    if (o.assert_targets) {
        for (const auto& c : checks) {
            if (c.evaluated && !c.pass) return 3;
        }
        if (failures > 0) return 3;
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        Options o;
        if (!parse(argc, argv, o)) {
            usage();
            return 2;
        }
        return run(o);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "opca-bench: %s\n", e.what());
        usage();
        return 2;
    }
}
