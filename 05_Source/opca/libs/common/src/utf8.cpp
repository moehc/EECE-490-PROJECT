#include "opca/common/utf8.hpp"

namespace opca {
namespace {

int sequence_length(unsigned char lead) {
    if (lead < 0x80) return 1;
    if ((lead & 0xE0) == 0xC0) return 2;
    if ((lead & 0xF0) == 0xE0) return 3;
    if ((lead & 0xF8) == 0xF0) return 4;
    return 0;  // continuation byte or invalid lead
}

}  // namespace

size_t utf8_incomplete_tail(std::string_view s) {
    // Look back at most 3 bytes for the lead byte of the last sequence.
    const size_t n = s.size();
    for (size_t back = 1; back <= 4 && back <= n; ++back) {
        const auto c = static_cast<unsigned char>(s[n - back]);
        if ((c & 0xC0) == 0x80) continue;  // continuation byte, keep looking
        const int len = sequence_length(c);
        if (len == 0) return 0;  // invalid lead: let it through rather than stall the stream
        return static_cast<size_t>(len) > back ? back : 0;
    }
    return 0;
}

bool utf8_valid(std::string_view s) {
    size_t i = 0;
    while (i < s.size()) {
        const auto c = static_cast<unsigned char>(s[i]);
        const int len = sequence_length(c);
        if (len == 0 || i + static_cast<size_t>(len) > s.size()) return false;
        for (int k = 1; k < len; ++k) {
            if ((static_cast<unsigned char>(s[i + static_cast<size_t>(k)]) & 0xC0) != 0x80) return false;
        }
        i += static_cast<size_t>(len);
    }
    return true;
}

}  // namespace opca
