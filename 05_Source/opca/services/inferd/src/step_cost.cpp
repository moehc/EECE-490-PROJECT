#include "opca/inferd/step_cost.hpp"

#include <algorithm>
#include <cmath>

namespace opca::inferd {
namespace {

constexpr double kDecay = 0.98;          // weight of the past per observation (~50-step memory)
constexpr double kMinSpread = 16.0 * 16; // variance of step sizes (tokens^2) needed to separate the two terms

}  // namespace

void StepCost::observe(double tokens, double ms) {
    if (!(tokens > 0) || !(ms > 0) || !std::isfinite(ms)) return;
    w_ = w_ * kDecay + 1.0;
    sx_ = sx_ * kDecay + tokens;
    sy_ = sy_ * kDecay + ms;
    sxx_ = sxx_ * kDecay + tokens * tokens;
    sxy_ = sxy_ * kDecay + tokens * ms;
}

bool StepCost::fitted() const {
    if (w_ < 3.0) return false;
    const double mx = sx_ / w_;
    const double var = sxx_ / w_ - mx * mx;
    if (var < kMinSpread) return false;
    double a = 0, b = 0;
    fit(a, b);
    return b > 0 && a >= 0;
}

void StepCost::fit(double& a, double& b) const {
    const double mx = sx_ / w_;
    const double my = sy_ / w_;
    const double var = sxx_ / w_ - mx * mx;
    const double cov = sxy_ / w_ - mx * my;
    b = var > 0 ? cov / var : 0;
    a = my - b * mx;
}

double StepCost::fixed_ms() const {
    if (!fitted()) return 0;
    double a = 0, b = 0;
    fit(a, b);
    return a;
}

double StepCost::per_token_ms() const {
    if (w_ <= 0 || sx_ <= 0) return 0;
    if (!fitted()) return sy_ / sx_;  // average cost per token: pessimistic, but safe
    double a = 0, b = 0;
    fit(a, b);
    return b;
}

size_t StepCost::tokens_within(double ms, size_t fallback) const {
    const double b = per_token_ms();
    if (b <= 0) return fallback;
    const double room = ms - fixed_ms();
    if (room <= 0) return 0;
    return static_cast<size_t>(room / b);
}

}  // namespace opca::inferd
