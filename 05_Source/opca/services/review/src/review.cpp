#include "opca/review/review.hpp"

#include "opca/common/log.hpp"
#include "opca/review/analyzers.hpp"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <future>
#include <random>
#include <sstream>

namespace opca::review {

namespace {

namespace fs = std::filesystem;
using json = nlohmann::json;
using Clock = std::chrono::steady_clock;

std::string random_id() {
    thread_local std::mt19937_64 rng{std::random_device{}()};
    char buf[33];
    std::snprintf(buf, sizeof buf, "%016llx%016llx", static_cast<unsigned long long>(rng()), static_cast<unsigned long long>(rng()));
    return buf;
}

const std::set<std::string> kAnalyzers = {"builtin", "secrets", "clang-tidy", "cppcheck", "semgrep"};

}  // namespace

const char* job_state_name(Reviewer::JobState s) {
    switch (s) {
        case Reviewer::JobState::Queued: return "queued";
        case Reviewer::JobState::Running: return "running";
        case Reviewer::JobState::Done: return "done";
        case Reviewer::JobState::Failed: return "failed";
    }
    return "failed";
}

bool safe_relative_path(const std::string& p) {
    if (p.empty() || p.size() > 512 || p.front() == '/' || p.find('\\') != std::string::npos) return false;
    for (unsigned char c : p) {
        if (c < 0x20 || c == 0x7F) return false;
    }
    std::istringstream in(p);
    std::string part;
    while (std::getline(in, part, '/')) {
        if (part.empty() || part == "." || part == ".." || part == ".git") return false;
    }
    return p.back() != '/';
}

ReviewRequest parse_request(const json& body, const Config& cfg) {
    if (!body.is_object()) throw RequestError("the request body must be a JSON object");
    ReviewRequest r;
    const auto files = body.find("files");
    if (files == body.end() || !files->is_array() || files->empty()) {
        throw RequestError("files is required: [{\"path\": \"src/a.cpp\", \"content\": \"...\"}]");
    }
    if (static_cast<int>(files->size()) > cfg.review.max_files) {
        throw RequestError("too many files (review.max_files = " + std::to_string(cfg.review.max_files) + ")");
    }
    std::set<std::string> seen;
    for (const auto& f : *files) {
        if (!f.is_object() || !f.contains("path") || !f["path"].is_string() || !f.contains("content") || !f["content"].is_string()) {
            throw RequestError("each file needs a string path and a string content");
        }
        SourceFile sf{f["path"].get<std::string>(), f["content"].get<std::string>()};
        if (!safe_relative_path(sf.path)) throw RequestError("unsafe file path: use a relative path without '..' (" + sf.path.substr(0, 80) + ")");
        if (sf.content.size() > cfg.review.max_file_bytes) throw RequestError("file too large: " + sf.path);
        if (!seen.insert(sf.path).second) throw RequestError("file listed twice: " + sf.path);
        r.files.push_back(std::move(sf));
    }
    if (const auto d = body.find("diff"); d != body.end()) {
        if (!d->is_string()) throw RequestError("diff must be a string (a unified diff)");
        r.diff = d->get<std::string>();
    }
    if (const auto o = body.find("options"); o != body.end()) {
        if (!o->is_object()) throw RequestError("options must be an object");
        r.llm = o->value("llm", true);
        if (const auto a = o->find("analyzers"); a != o->end()) {
            if (!a->is_array()) throw RequestError("options.analyzers must be a list");
            for (const auto& x : *a) {
                if (!x.is_string() || !kAnalyzers.count(x.get<std::string>())) {
                    throw RequestError("options.analyzers entries must be builtin, secrets, clang-tidy, cppcheck or semgrep");
                }
                r.analyzers.insert(x.get<std::string>());
            }
        }
    }
    return r;
}

std::map<std::string, std::set<int>> changed_lines(const std::string& diff) {
    std::map<std::string, std::set<int>> out;
    std::istringstream in(diff);
    std::string line, file;
    int next = 0;
    bool in_hunk = false;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.rfind("+++ ", 0) == 0) {
            file = line.substr(4);
            if (const auto tab = file.find('\t'); tab != std::string::npos) file.resize(tab);
            if (file.rfind("b/", 0) == 0) file = file.substr(2);
            in_hunk = false;
            continue;
        }
        if (line.rfind("--- ", 0) == 0 && !in_hunk) continue;
        if (line.rfind("@@", 0) == 0) {
            // @@ -a,b +c,d @@
            const auto plus = line.find('+', 2);
            if (plus == std::string::npos) continue;
            next = std::atoi(line.c_str() + plus + 1);
            in_hunk = true;
            continue;
        }
        if (!in_hunk || file.empty() || file == "/dev/null") continue;
        if (!line.empty() && line[0] == '+') out[file].insert(next++);
        else if (!line.empty() && line[0] == '-') continue;
        else if (!line.empty() && line[0] == '\\') continue;  // "\ No newline at end of file"
        else ++next;
    }
    return out;
}

Reviewer::Reviewer(const Config& cfg, metrics::Registry& metrics) : cfg_(cfg), metrics_(metrics), triager_(cfg.llm, cfg.analyzers) {
    fs::create_directories(cfg_.review.work_dir);
}

Reviewer::~Reviewer() {
    std::lock_guard lock(threads_mutex_);
    for (auto& t : job_threads_) {
        if (t.thread.joinable()) t.thread.join();
    }
}

Report Reviewer::run(const ReviewRequest& req) {
    {
        std::unique_lock lock(slots_mutex_);
        slots_cv_.wait(lock, [this] { return running_ < cfg_.review.max_jobs; });
        ++running_;
    }
    struct Release {
        Reviewer* r;
        ~Release() {
            {
                std::lock_guard lock(r->slots_mutex_);
                --r->running_;
            }
            r->slots_cv_.notify_one();
        }
    } release{this};

    const auto t0 = Clock::now();
    Report report;
    report.id = random_id();
    report.files = static_cast<int>(req.files.size());
    const fs::path dir = fs::path(cfg_.review.work_dir) / report.id;
    fs::create_directories(dir);
    fs::permissions(dir, fs::perms::owner_all);
    struct Cleanup {
        fs::path d;
        ~Cleanup() {
            std::error_code ec;
            fs::remove_all(d, ec);
        }
    } cleanup{dir};

    std::map<std::string, std::string> contents;
    std::vector<std::string> paths;
    for (const auto& f : req.files) {
        const fs::path p = dir / f.path;
        fs::create_directories(p.parent_path());
        std::ofstream out(p, std::ios::binary);
        out << f.content;
        contents[f.path] = f.content;
        paths.push_back(f.path);
    }
    auto wanted = [&](const char* name) { return req.analyzers.empty() || req.analyzers.count(name); };

    // External tools run in parallel with the in-process scans.
    std::vector<std::future<AnalyzerOutput>> external;
    const std::string d = dir.string();
    if (wanted("clang-tidy")) external.push_back(std::async(std::launch::async, [&] { return run_clang_tidy(cfg_.analyzers, d, paths); }));
    if (wanted("cppcheck")) external.push_back(std::async(std::launch::async, [&] { return run_cppcheck(cfg_.analyzers, d, paths); }));
    if (wanted("semgrep")) external.push_back(std::async(std::launch::async, [&] { return run_semgrep(cfg_.analyzers, d, paths); }));

    std::vector<Finding> all;
    for (const auto& [name, on, fn] : {std::tuple{"opca-rules", cfg_.analyzers.builtin && wanted("builtin"), &builtin_scan},
                                       std::tuple{"opca-secrets", cfg_.analyzers.secrets && wanted("secrets"), &secret_scan}}) {
        ToolRun tr;
        tr.name = name;
        tr.version = OPCA_VERSION;
        if (!on) {
            tr.status = "skipped";
            tr.detail = "disabled";
            report.tools.push_back(tr);
            continue;
        }
        const auto s = Clock::now();
        for (const auto& f : req.files) {
            for (auto& x : fn(f)) {
                all.push_back(std::move(x));
                ++tr.findings;
            }
        }
        tr.status = "ok";
        tr.ms = std::chrono::duration<double, std::milli>(Clock::now() - s).count();
        report.tools.push_back(tr);
    }
    for (auto& fut : external) {
        auto out = fut.get();
        for (auto& x : out.findings) {
            // Tools may report on files they found themselves (headers next to ours); keep ours only.
            if (contents.count(x.file)) {
                if (x.snippet.empty()) x.snippet = source_line(contents[x.file], x.line);
                all.push_back(std::move(x));
            }
        }
        report.tools.push_back(out.run);
        metrics_.counter("opca_review_tool_runs_total", "Analyzer runs", {{"tool", out.run.name}, {"status", out.run.status}}).inc();
    }

    auto merged = merge_findings(std::move(all));
    if (!req.diff.empty()) {
        const auto changed = changed_lines(req.diff);
        merged.erase(std::remove_if(merged.begin(), merged.end(),
                                    [&](const Finding& f) {
                                        const auto it = changed.find(f.file);
                                        if (it == changed.end()) return true;
                                        for (int l = f.line; l <= std::max(f.line, f.end_line); ++l) {
                                            if (it->second.count(l)) return false;
                                        }
                                        return true;
                                    }),
                     merged.end());
    }
    if (static_cast<int>(merged.size()) > cfg_.review.max_findings) {
        merged.resize(static_cast<size_t>(cfg_.review.max_findings));
        report.truncated = true;
    }
    if (req.llm && triager_.enabled()) {
        const auto s = Clock::now();
        triager_.run(merged, contents, d);
        ToolRun tr;
        tr.name = "model-triage";
        tr.status = "ok";
        tr.ms = std::chrono::duration<double, std::milli>(Clock::now() - s).count();
        for (const auto& f : merged) tr.findings += f.triage.done ? 1 : 0;
        report.tools.push_back(tr);
    }
    report.findings = std::move(merged);
    report.ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    metrics_.counter("opca_review_reviews_total", "Reviews completed").inc();
    metrics_.counter("opca_review_findings_total", "Findings reported").inc(static_cast<double>(report.findings.size()));
    metrics_.histogram("opca_review_seconds", "Review duration", {0.1, 0.5, 1, 2, 5, 10, 30, 60, 120, 300, 600})
        .observe(report.ms / 1000.0);
    return report;
}

std::string Reviewer::submit(ReviewRequest req) {
    expire_jobs();
    auto job = std::make_shared<Job>();
    job->id = random_id();
    job->user = req.user;
    {
        std::lock_guard lock(jobs_mutex_);
        jobs_[job->id] = job;
    }
    std::lock_guard threads_lock(threads_mutex_);
    // Reap threads of finished jobs.
    for (auto it = job_threads_.begin(); it != job_threads_.end();) {
        if (it->done->load()) {
            it->thread.join();
            it = job_threads_.erase(it);
        } else {
            ++it;
        }
    }
    auto done = std::make_shared<std::atomic<bool>>(false);
    std::thread worker([this, job, done, r = std::move(req)] {
        {
            std::lock_guard lock(jobs_mutex_);
            job->state = JobState::Running;
        }
        try {
            Report rep = run(r);
            std::lock_guard lock(jobs_mutex_);
            job->report = std::move(rep);
            job->state = JobState::Done;
        } catch (const std::exception& e) {
            std::lock_guard lock(jobs_mutex_);
            job->state = JobState::Failed;
            job->error = e.what();
        }
        {
            std::lock_guard lock(jobs_mutex_);
            job->finished = Clock::now();
        }
        done->store(true);
    });
    job_threads_.push_back({std::move(worker), done});
    return job->id;
}

std::optional<Reviewer::Job> Reviewer::job(const std::string& id, const std::string& user) {
    std::lock_guard lock(jobs_mutex_);
    const auto it = jobs_.find(id);
    if (it == jobs_.end() || it->second->user != user) return std::nullopt;  // other users' jobs do not exist for you
    return *it->second;
}

void Reviewer::expire_jobs() {
    std::lock_guard lock(jobs_mutex_);
    const auto now = Clock::now();
    for (auto it = jobs_.begin(); it != jobs_.end();) {
        const auto& j = *it->second;
        const bool finished = j.state == JobState::Done || j.state == JobState::Failed;
        if (finished && now - j.finished > std::chrono::seconds(cfg_.review.job_ttl_s)) it = jobs_.erase(it);
        else ++it;
    }
}

}  // namespace opca::review
