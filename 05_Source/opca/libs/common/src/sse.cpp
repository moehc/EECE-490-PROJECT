#include "opca/common/sse.hpp"

namespace opca {

std::string sse_event(std::string_view payload) {
    std::string out;
    out.reserve(payload.size() + 16);
    size_t start = 0;
    while (true) {
        const size_t nl = payload.find('\n', start);
        out += "data: ";
        if (nl == std::string_view::npos) {
            out.append(payload.substr(start));
            out += "\n";
            break;
        }
        out.append(payload.substr(start, nl - start));
        out += "\n";
        start = nl + 1;
    }
    out += "\n";
    return out;
}

void SseParser::feed(std::string_view chunk, const Callback& on_event) {
    buffer_.append(chunk);
    size_t pos = 0;
    while (true) {
        const size_t nl = buffer_.find('\n', pos);
        if (nl == std::string::npos) break;
        std::string_view line(buffer_.data() + pos, nl - pos);
        if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
        process_line(line, on_event);
        pos = nl + 1;
    }
    buffer_.erase(0, pos);
}

void SseParser::process_line(std::string_view line, const Callback& on_event) {
    if (line.empty()) {
        if (has_data_) {
            on_event(data_);
        }
        data_.clear();
        has_data_ = false;
        return;
    }
    if (line.front() == ':') return;  // comment
    const size_t colon = line.find(':');
    std::string_view field = line.substr(0, colon);
    std::string_view value = colon == std::string_view::npos ? std::string_view{} : line.substr(colon + 1);
    if (!value.empty() && value.front() == ' ') value.remove_prefix(1);
    if (field == "data") {
        if (has_data_) data_ += '\n';
        data_.append(value);
        has_data_ = true;
    }
}

}  // namespace opca
