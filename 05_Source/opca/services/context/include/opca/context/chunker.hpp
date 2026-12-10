#pragma once
// Splits source files into retrieval chunks along syntax boundaries.
//
// With a tree-sitter grammar (C, C++, Python, JavaScript, TypeScript) the file's top-level nodes
// become units: functions, classes, structs, namespaces, declarations, preprocessor blocks, with the
// comments directly above a definition attached to it. A unit larger than the token limit is opened
// up (namespace, class, extern "C", #ifdef and export bodies are split into their members, with the
// opening lines kept as a header unit); a unit that cannot be opened is cut into line windows.
// Consecutive small units are then packed into chunks up to the limit, so a chunk never starts in
// the middle of a function unless the function alone exceeds the limit.
// Other languages fall back to overlapping line windows.

#include "opca/context/config.hpp"

#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace opca::context {

// Counts tokens with the completion model's vocabulary (llama.cpp, vocabulary only), or estimates
// (bytes / 3, rounded up: never under-counts code) when no model is configured.
class Tokenizer {
public:
    virtual ~Tokenizer() = default;
    virtual int count(std::string_view text) const = 0;
    virtual bool exact() const = 0;
};

// Throws std::runtime_error if the model cannot be read.
std::unique_ptr<Tokenizer> make_tokenizer(const std::string& model_path);

enum class Lang { C, Cpp, Python, JavaScript, TypeScript, Other };
Lang language_for(std::string_view path);
const char* lang_name(Lang lang);

struct Chunk {
    int start_line = 0;  // 1-based, inclusive
    int end_line = 0;
    std::string symbol;  // first definition's name, "" if none
    std::string kind;    // syntax node type of the first definition, "window" for line windows
    std::string text;
    int tokens = 0;
};

class Chunker {
public:
    Chunker(const Config::Chunking& cfg, const Tokenizer& tokenizer) : cfg_(cfg), tok_(tokenizer) {}
    std::vector<Chunk> chunk(std::string_view path, std::string_view content) const;

    // Line-window chunking (exposed for tests and for files without a grammar).
    std::vector<Chunk> windows(std::string_view content, int first_line, int last_line) const;

private:
    const Config::Chunking& cfg_;
    const Tokenizer& tok_;
};

// File filters shared by the indexer.
bool wanted_path(std::string_view path, const Config::Index& cfg);  // extension and excluded directories
bool looks_binary(std::string_view content);                         // NUL byte in the first 8 KiB
bool looks_generated(std::string_view path, std::string_view content);  // markers and generated-file names

}  // namespace opca::context
