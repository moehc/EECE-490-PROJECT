#pragma once
// Recognises a fill-in-the-middle prompt that a client built itself with Qwen2.5-Coder's special
// tokens (Continue's llama.cpp provider does this), so the service can treat it as a structured FIM
// request: its own stable prompt layout (KV-cache reuse) and room for repository context.
//
//   [<|repo_name|>name\n] [<|file_sep|>path\ncontent]... [<|file_sep|>current_path\n]
//   <|fim_prefix|>PREFIX<|fim_suffix|>SUFFIX<|fim_middle|>
//
// Anything else (including text after <|fim_middle|>) is not recognised and stays a raw prompt.

#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace opca {

struct FimText {
    std::string prefix;
    std::string suffix;
    std::string filename;  // current file, from the last <|file_sep|> before <|fim_prefix|>
    std::string repo;
    std::vector<std::pair<std::string, std::string>> extra;  // (filename, text) of other files
};

std::optional<FimText> parse_fim_text(std::string_view prompt);

}  // namespace opca
