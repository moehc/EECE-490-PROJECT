#pragma once
// Server-Sent Events framing (https://html.spec.whatwg.org/multipage/server-sent-events.html).

#include <functional>
#include <string>
#include <string_view>

namespace opca {

// Frames one event: "data: <line>\n" per line of payload, then a blank line.
std::string sse_event(std::string_view payload);

// Incremental parser for a text/event-stream body. Feed raw bytes as they arrive; the callback
// gets each complete event's data (multi-line data joined with '\n'). Comments, "event:",
// "id:" and "retry:" fields are accepted and ignored.
class SseParser {
public:
    using Callback = std::function<void(const std::string& data)>;
    void feed(std::string_view chunk, const Callback& on_event);

private:
    void process_line(std::string_view line, const Callback& on_event);
    std::string buffer_;
    std::string data_;
    bool has_data_ = false;
};

}  // namespace opca
