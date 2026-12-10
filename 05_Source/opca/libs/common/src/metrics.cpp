#include "opca/common/metrics.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <sstream>
#include <stdexcept>

namespace opca::metrics {
namespace {

void atomic_add(std::atomic<double>& target, double v) {
    double current = target.load();
    while (!target.compare_exchange_weak(current, current + v)) {
    }
}

std::string format_value(double v) {
    if (std::isnan(v)) return "NaN";
    if (std::isinf(v)) return v > 0 ? "+Inf" : "-Inf";
    if (v == std::floor(v) && std::fabs(v) < 1e15) {
        char buf[32];
        std::snprintf(buf, sizeof buf, "%.0f", v);
        return buf;
    }
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.9g", v);
    return buf;
}

std::string escape_label_value(const std::string& v) {
    std::string out;
    out.reserve(v.size());
    for (const char c : v) {
        if (c == '\\') out += "\\\\";
        else if (c == '"') out += "\\\"";
        else if (c == '\n') out += "\\n";
        else out += c;
    }
    return out;
}

}  // namespace

void Counter::inc(double v) {
    if (v < 0) throw std::invalid_argument("counter increments must be non-negative");
    atomic_add(value_, v);
}

void Gauge::add(double v) { atomic_add(value_, v); }

Histogram::Histogram(std::vector<double> upper_bounds) : bounds_(std::move(upper_bounds)) {
    std::sort(bounds_.begin(), bounds_.end());
    counts_.assign(bounds_.size() + 1, 0);
}

void Histogram::observe(double v) {
    const auto it = std::lower_bound(bounds_.begin(), bounds_.end(), v);
    const size_t idx = static_cast<size_t>(it - bounds_.begin());
    std::lock_guard<std::mutex> lock(mutex_);
    counts_[idx] += 1;
    sum_ += v;
    count_ += 1;
}

Histogram::Snapshot Histogram::snapshot() const {
    std::lock_guard<std::mutex> lock(mutex_);
    Snapshot s;
    s.upper_bounds = bounds_;
    s.cumulative_counts.resize(counts_.size());
    uint64_t running = 0;
    for (size_t i = 0; i < counts_.size(); ++i) {
        running += counts_[i];
        s.cumulative_counts[i] = running;
    }
    s.sum = sum_;
    s.count = count_;
    return s;
}

std::string format_labels(const Labels& labels) {
    if (labels.empty()) return "";
    std::string out = "{";
    for (size_t i = 0; i < labels.size(); ++i) {
        if (i) out += ",";
        out += labels[i].first + "=\"" + escape_label_value(labels[i].second) + "\"";
    }
    out += "}";
    return out;
}

Registry::Family& Registry::family(const std::string& name, const std::string& help, Type type) {
    auto [it, inserted] = families_.try_emplace(name);
    if (inserted) {
        it->second.type = type;
        it->second.help = help;
    } else if (it->second.type != type) {
        throw std::logic_error("metric " + name + " registered with two different types");
    }
    return it->second;
}

Counter& Registry::counter(const std::string& name, const std::string& help, const Labels& labels) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto& fam = family(name, help, Type::Counter);
    auto& slot = fam.counters[format_labels(labels)];
    if (!slot) slot = std::make_unique<Counter>();
    return *slot;
}

Gauge& Registry::gauge(const std::string& name, const std::string& help, const Labels& labels) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto& fam = family(name, help, Type::Gauge);
    auto& slot = fam.gauges[format_labels(labels)];
    if (!slot) slot = std::make_unique<Gauge>();
    return *slot;
}

Histogram& Registry::histogram(const std::string& name, const std::string& help, const std::vector<double>& bounds,
                               const Labels& labels) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto& fam = family(name, help, Type::Histogram);
    auto& slot = fam.histograms[format_labels(labels)];
    if (!slot) slot = std::make_unique<Histogram>(bounds);
    return *slot;
}

const std::vector<double>& Registry::latency_buckets_seconds() {
    static const std::vector<double> buckets = {0.005, 0.01, 0.025, 0.05, 0.075, 0.1,  0.15, 0.2, 0.3,
                                                0.4,   0.5,  0.75,  1.0,  2.0,   5.0,  10.0, 30.0};
    return buckets;
}

std::string Registry::render() const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::ostringstream out;
    for (const auto& [name, fam] : families_) {
        out << "# HELP " << name << " " << fam.help << "\n";
        switch (fam.type) {
            case Type::Counter:
                out << "# TYPE " << name << " counter\n";
                for (const auto& [labels, c] : fam.counters) out << name << labels << " " << format_value(c->value()) << "\n";
                break;
            case Type::Gauge:
                out << "# TYPE " << name << " gauge\n";
                for (const auto& [labels, g] : fam.gauges) out << name << labels << " " << format_value(g->value()) << "\n";
                break;
            case Type::Histogram: {
                out << "# TYPE " << name << " histogram\n";
                for (const auto& entry : fam.histograms) {
                    const std::string& labels = entry.first;  // a plain reference: lambdas may capture it
                    const auto snap = entry.second->snapshot();
                    // labels is already formatted as {..}; splice "le" in before the closing brace.
                    auto bucket_labels = [&labels](const std::string& le) {
                        if (labels.empty()) return "{le=\"" + le + "\"}";
                        return labels.substr(0, labels.size() - 1) + ",le=\"" + le + "\"}";
                    };
                    for (size_t i = 0; i < snap.upper_bounds.size(); ++i) {
                        out << name << "_bucket" << bucket_labels(format_value(snap.upper_bounds[i])) << " "
                            << snap.cumulative_counts[i] << "\n";
                    }
                    out << name << "_bucket" << bucket_labels("+Inf") << " " << snap.cumulative_counts.back() << "\n";
                    out << name << "_sum" << labels << " " << format_value(snap.sum) << "\n";
                    out << name << "_count" << labels << " " << snap.count << "\n";
                }
                break;
            }
        }
    }
    return out.str();
}

}  // namespace opca::metrics
