#pragma once

#include <cstddef>
#include <string_view>

namespace opca {

// Number of trailing bytes of s that start a UTF-8 sequence which is not yet complete (0-3).
// Streaming detokenizers hold these bytes back until the next token completes the character.
size_t utf8_incomplete_tail(std::string_view s);

// True if s is well-formed UTF-8.
bool utf8_valid(std::string_view s);

}  // namespace opca
