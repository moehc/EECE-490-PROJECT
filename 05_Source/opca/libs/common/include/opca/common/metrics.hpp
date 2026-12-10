#pragma once
// Prometheus metrics with text exposition (format 0.0.4). Label values are a closed set chosen
// by the code (model id, kind, outcome); request content never becomes a label (threat model E5).

#include <atomic>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace opca::metrics {

using Labels = std::vector<std::pair<std::string, std::string>>;

class Counter {
public:
    void inc(double v = 1.0);
    double value() const { return value_.load(); }
private:
    std::atomic<double> value_{0.0};
};

class Gauge {
public:
    void set(double v) { value_.store(v); }
    void add(double v);
    double value() const { return value_.load(); }
private:
    std::atomic<double> value_{0.0};
};

class Histogram {
public:
    explicit Histogram(std::vector<double> upper_bounds);
    void observe(double v);
    struct Snapshot {
        std::vector<double> upper_bounds;
        std::vector<uint64_t> cumulative_counts;  // one per bound, then +Inf last
        double sum = 0.0;
        uint64_t count = 0;
    };
    Snapshot snapshot() const;
private:
    std::vector<double> bounds_;
    mutable std::mutex mutex_;
    std::vector<uint64_t> counts_;  // non-cumulative, bounds_.size() + 1 entries
    double sum_ = 0.0;
    uint64_t count_ = 0;
};

class Registry {
public:
    Counter& counter(const std::string& name, const std::string& help, const Labels& labels = {});
    Gauge& gauge(const std::string& name, const std::string& help, const Labels& labels = {});
    Histogram& histogram(const std::string& name, const std::string& help, const std::vector<double>& bounds,
                         const Labels& labels = {});
    // Text exposition of every metric, families in name order.
    std::string render() const;

    static const std::vector<double>& latency_buckets_seconds();

private:
    enum class Type { Counter, Gauge, Histogram };
    struct Family {
        Type type;
        std::string help;
        std::map<std::string, std::unique_ptr<Counter>> counters;
        std::map<std::string, std::unique_ptr<Gauge>> gauges;
        std::map<std::string, std::unique_ptr<Histogram>> histograms;
    };
    Family& family(const std::string& name, const std::string& help, Type type);

    mutable std::mutex mutex_;
    std::map<std::string, Family> families_;
};

// Serialises labels as {a="x",b="y"} with Prometheus escaping; "" when empty.
std::string format_labels(const Labels& labels);

}  // namespace opca::metrics
