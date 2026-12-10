#pragma once
// Per-user admission control: a request-rate token bucket, generated- and prompt-token buckets that
// are charged after each request (and may go negative, which blocks the user until they refill), and
// a cap on requests in flight. Buckets hold one minute's worth, so short bursts are free.

#include "opca/gateway/config.hpp"

#include <chrono>
#include <map>
#include <memory>
#include <mutex>
#include <string>

namespace opca::gateway {

class Limiter {
public:
    using Clock = std::chrono::steady_clock;

    explicit Limiter(const Config& cfg);

    struct Rejection {
        std::string reason;  // "requests", "completion_tokens", "prompt_tokens", "concurrency"
        int retry_after_s = 1;
    };

    // Holds one of the user's concurrency slots until destroyed.
    class Lease {
    public:
        Lease() = default;
        Lease(Lease&& o) noexcept : owner_(o.owner_), user_(std::move(o.user_)) { o.owner_ = nullptr; }
        Lease& operator=(Lease&&) = delete;
        Lease(const Lease&) = delete;
        ~Lease();
        explicit operator bool() const { return owner_ != nullptr; }

    private:
        friend class Limiter;
        Lease(Limiter* owner, std::string user) : owner_(owner), user_(std::move(user)) {}
        Limiter* owner_ = nullptr;
        std::string user_;
    };

    // Admits a request (taking one request token and a concurrency slot) or explains why not.
    Lease admit(const std::string& user, Rejection& why, Clock::time_point now = Clock::now());

    // Charges tokens a finished request used. Negative counts are ignored.
    void charge(const std::string& user, int prompt_tokens, int completion_tokens, Clock::time_point now = Clock::now());

    int in_flight(const std::string& user) const;

private:
    struct Bucket {
        double level = 0;
        double capacity = 0;
        double per_second = 0;
        Clock::time_point updated{};
        void refill(Clock::time_point now);
        int seconds_until(double needed) const;  // until level >= needed
    };
    struct User {
        Bucket requests;
        Bucket completion;
        Bucket prompt;
        int in_flight = 0;
        int max_concurrent = 1;
    };
    User& user(const std::string& name, Clock::time_point now);
    void release(const std::string& name);

    const Config& cfg_;
    mutable std::mutex mutex_;
    std::map<std::string, User> users_;
};

}  // namespace opca::gateway
