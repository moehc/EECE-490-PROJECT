#pragma once

#include <cstddef>
#include <vector>

namespace opca::stats {

// Percentile with linear interpolation between closest ranks; p in [0, 100].
// Returns NaN for an empty sample.
double percentile(std::vector<double> values, double p);

struct Summary {
    size_t n = 0;
    double min = 0, mean = 0, p50 = 0, p90 = 0, p95 = 0, p99 = 0, max = 0;
};
Summary summarize(const std::vector<double>& values);

}  // namespace opca::stats
