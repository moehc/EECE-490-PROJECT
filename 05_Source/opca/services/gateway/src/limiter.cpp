#include "opca/gateway/limiter.hpp"

#include <algorithm>
#include <cmath>

namespace opca::gateway {

namespace {

constexpr int kMaxRetryAfterS = 60;

}  // namespace

void Limiter::Bucket::refill(Clock::time_point now) {
    if (now > updated) {
        const double dt = std::chrono::duration<double>(now - updated).count();
        level = std::min(capacity, level + dt * per_second);
        updated = now;
    }
}

int Limiter::Bucket::seconds_until(double needed) const {
    if (level >= needed || per_second <= 0) return 1;
    const double s = std::ceil((needed - level) / per_second);
    return std::clamp(static_cast<int>(s), 1, kMaxRetryAfterS);
}

Limiter::Lease::~Lease() {
    if (owner_) owner_->release(user_);
}

Limiter::Limiter(const Config& cfg) : cfg_(cfg) {}

Limiter::User& Limiter::user(const std::string& name, Clock::time_point now) {
    auto it = users_.find(name);
    if (it != users_.end()) return it->second;
    const Limits& l = cfg_.limits_for(name);
    User u;
    auto init = [now](Bucket& b, int per_minute) {
        b.capacity = per_minute;
        b.level = per_minute;
        b.per_second = per_minute / 60.0;
        b.updated = now;
    };
    init(u.requests, l.requests_per_minute);
    init(u.completion, l.completion_tokens_per_minute);
    init(u.prompt, l.prompt_tokens_per_minute);
    u.max_concurrent = l.max_concurrent;
    return users_.emplace(name, u).first->second;
}

Limiter::Lease Limiter::admit(const std::string& name, Rejection& why, Clock::time_point now) {
    std::lock_guard lock(mutex_);
    User& u = user(name, now);
    u.requests.refill(now);
    u.completion.refill(now);
    u.prompt.refill(now);
    if (u.in_flight >= u.max_concurrent) {
        why = {"concurrency", 1};
        return {};
    }
    if (u.completion.capacity > 0 && u.completion.level <= 0) {
        why = {"completion_tokens", u.completion.seconds_until(1)};
        return {};
    }
    if (u.prompt.capacity > 0 && u.prompt.level <= 0) {
        why = {"prompt_tokens", u.prompt.seconds_until(1)};
        return {};
    }
    if (u.requests.level < 1) {
        why = {"requests", u.requests.seconds_until(1)};
        return {};
    }
    u.requests.level -= 1;
    ++u.in_flight;
    return Lease(this, name);
}

void Limiter::charge(const std::string& name, int prompt_tokens, int completion_tokens, Clock::time_point now) {
    std::lock_guard lock(mutex_);
    User& u = user(name, now);
    if (u.completion.capacity > 0 && completion_tokens > 0) {
        u.completion.refill(now);
        u.completion.level -= completion_tokens;
    }
    if (u.prompt.capacity > 0 && prompt_tokens > 0) {
        u.prompt.refill(now);
        u.prompt.level -= prompt_tokens;
    }
}

int Limiter::in_flight(const std::string& name) const {
    std::lock_guard lock(mutex_);
    const auto it = users_.find(name);
    return it == users_.end() ? 0 : it->second.in_flight;
}

void Limiter::release(const std::string& name) {
    std::lock_guard lock(mutex_);
    const auto it = users_.find(name);
    if (it != users_.end() && it->second.in_flight > 0) --it->second.in_flight;
}

}  // namespace opca::gateway
