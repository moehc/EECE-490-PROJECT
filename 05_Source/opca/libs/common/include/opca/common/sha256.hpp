#pragma once

#include <cstddef>
#include <string>
#include <string_view>

namespace opca {

// Lower-case hex SHA-256 of a whole file. Throws std::runtime_error if the file cannot be read.
std::string sha256_file(const std::string& path);

// Lower-case hex SHA-256 of a buffer.
std::string sha256_hex(std::string_view data);

// Constant-time comparison of two hex digests (case-insensitive).
bool digest_equal(std::string_view a, std::string_view b);

}  // namespace opca
