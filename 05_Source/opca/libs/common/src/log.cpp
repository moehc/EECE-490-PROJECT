#include "opca/common/log.hpp"

#include <atomic>
#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <ctime>
#include <mutex>
#include <string>

namespace opca::log {
namespace {

std::atomic<int> g_level{static_cast<int>(Level::Info)};
std::atomic<bool> g_json{false};
std::mutex g_mutex;

const char* level_name(Level level) {
    switch (level) {
        case Level::Debug: return "debug";
        case Level::Info:  return "info";
        case Level::Warn:  return "warn";
        case Level::Error: return "error";
    }
    return "info";
}

std::string timestamp() {
    using namespace std::chrono;
    const auto now = system_clock::now();
    const auto secs = system_clock::to_time_t(now);
    const auto ms = duration_cast<milliseconds>(now.time_since_epoch()).count() % 1000;
    std::tm tm{};
    gmtime_r(&secs, &tm);
    char buf[96];  // sized for the compiler's worst case of every %d field
    std::snprintf(buf, sizeof buf, "%04d-%02d-%02dT%02d:%02d:%02d.%03dZ", tm.tm_year + 1900, tm.tm_mon + 1,
                  tm.tm_mday, tm.tm_hour, tm.tm_min, tm.tm_sec, static_cast<int>(ms));
    return buf;
}

std::string json_escape(const std::string& in) {
    std::string out;
    out.reserve(in.size() + 8);
    for (const unsigned char c : in) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char esc[8];
                    std::snprintf(esc, sizeof esc, "\\u%04x", c);
                    out += esc;
                } else {
                    out += static_cast<char>(c);
                }
        }
    }
    return out;
}

}  // namespace

void set_level(Level level) { g_level.store(static_cast<int>(level)); }
Level level() { return static_cast<Level>(g_level.load()); }
void set_json(bool json) { g_json.store(json); }

bool set_level_from_string(const std::string& name) {
    if (name == "debug") { set_level(Level::Debug); return true; }
    if (name == "info")  { set_level(Level::Info);  return true; }
    if (name == "warn")  { set_level(Level::Warn);  return true; }
    if (name == "error") { set_level(Level::Error); return true; }
    return false;
}

void write(Level lvl, const char* component, const char* fmt, ...) {
    if (static_cast<int>(lvl) < g_level.load()) {
        return;
    }
    char stack_buf[1024];
    std::string message;
    va_list args;
    va_start(args, fmt);
    va_list args_copy;
    va_copy(args_copy, args);
    const int n = std::vsnprintf(stack_buf, sizeof stack_buf, fmt, args);
    va_end(args);
    if (n >= 0 && static_cast<size_t>(n) < sizeof stack_buf) {
        message.assign(stack_buf, static_cast<size_t>(n));
    } else if (n >= 0) {
        message.resize(static_cast<size_t>(n) + 1);
        std::vsnprintf(message.data(), message.size(), fmt, args_copy);
        message.resize(static_cast<size_t>(n));
    }
    va_end(args_copy);

    const std::string ts = timestamp();
    std::lock_guard<std::mutex> lock(g_mutex);
    if (g_json.load()) {
        std::fprintf(stderr, "{\"ts\":\"%s\",\"level\":\"%s\",\"component\":\"%s\",\"msg\":\"%s\"}\n", ts.c_str(),
                     level_name(lvl), json_escape(component).c_str(), json_escape(message).c_str());
    } else {
        std::fprintf(stderr, "%s %-5s %s: %s\n", ts.c_str(), level_name(lvl), component, message.c_str());
    }
    std::fflush(stderr);
}

}  // namespace opca::log
