#pragma once
// Source files for the inline-completion benchmark, and the cursor positions of a simulated
// developer typing through them.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace opca::bench {

struct SourceFile {
    std::string name;
    std::string text;
};

// Four files (C++, Python, Go, TypeScript) written for this benchmark, ~4-6 KB each.
const std::vector<SourceFile>& builtin_corpus();

// Reads up to max_files source files (by extension) of at most max_bytes each from a directory
// tree. Throws std::runtime_error if none are found.
std::vector<SourceFile> load_corpus(const std::string& dir, size_t max_files = 64, size_t max_bytes = 64 * 1024);

// Cursor positions for typing through `text` from `start`: one position after each word, the way
// an editor fires a completion request when the developer pauses after a word.
std::vector<size_t> typing_positions(const std::string& text, size_t start, size_t max_positions);

// A start offset at the beginning of a line in the middle half of the file, chosen by `seed`.
size_t typing_start(const std::string& text, uint64_t seed);

// Indentation (columns) of the line containing `pos`, as llama.vscode sends in n_indent.
int line_indent(const std::string& text, size_t pos);

}  // namespace opca::bench
