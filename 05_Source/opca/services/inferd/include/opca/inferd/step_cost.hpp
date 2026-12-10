#pragma once
// Online model of what one llama_process step costs: step_ms = fixed_ms + per_token_ms x tokens.
// The fixed part is reading the weights (it dominates decode steps); the per-token part is the
// compute that grows with the batch. The scheduler turns time budgets (a 110 ms cold-slot prompt,
// a 15 ms chunk while completions are active) into token counts with it. Fitted by least squares
// with exponential forgetting, so it follows changes in clock speed or context length.

#include <cstddef>

namespace opca::inferd {

class StepCost {
public:
    void observe(double tokens, double ms);
    // True once there are enough steps of different sizes for a two-parameter fit.
    bool fitted() const;
    double fixed_ms() const;
    double per_token_ms() const;  // 0 until anything has been observed
    // Tokens one step can take within `ms` (0 when not even the fixed cost fits), or `fallback`
    // before any observation.
    size_t tokens_within(double ms, size_t fallback) const;

private:
    void fit(double& a, double& b) const;
    double w_ = 0, sx_ = 0, sy_ = 0, sxx_ = 0, sxy_ = 0;
};

}  // namespace opca::inferd
