#pragma once
// Minimal structured logger. It never receives request content: callers log ids, sizes and
// timings only (see the threat model, E5). Output goes to stderr, one line per record.

#include <string>

namespace opca::log {

enum class Level { Debug = 0, Info = 1, Warn = 2, Error = 3 };

void set_level(Level level);
Level level();
// Accepts "debug", "info", "warn", "error". Returns false for anything else.
bool set_level_from_string(const std::string& name);
// true: JSON Lines records; false: human-readable text.
void set_json(bool json);

#if defined(__GNUC__) || defined(__clang__)
__attribute__((format(printf, 3, 4)))
#endif
void write(Level level, const char* component, const char* fmt, ...);

}  // namespace opca::log

#define OPCA_LOG_DEBUG(component, ...) ::opca::log::write(::opca::log::Level::Debug, component, __VA_ARGS__)
#define OPCA_LOG_INFO(component, ...)  ::opca::log::write(::opca::log::Level::Info, component, __VA_ARGS__)
#define OPCA_LOG_WARN(component, ...)  ::opca::log::write(::opca::log::Level::Warn, component, __VA_ARGS__)
#define OPCA_LOG_ERROR(component, ...) ::opca::log::write(::opca::log::Level::Error, component, __VA_ARGS__)
