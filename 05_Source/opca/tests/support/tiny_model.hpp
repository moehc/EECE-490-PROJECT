#pragma once
// Test models generated at test time: a random-weight qwen2 GGUF (a few hundred KB) with a real
// byte-level BPE vocabulary and the Qwen special tokens, so tokenization, FIM layout, chat templates,
// batching, KV-cache reuse, embeddings and LoRA all run through llama.cpp exactly as with a real model.
// The output text is meaningless; tests check mechanics, not quality.

#include <cstdint>
#include <string>

namespace opca::testing {

struct TinyModelOptions {
    uint32_t n_embd = 64;
    uint32_t n_layer = 2;
    uint32_t n_head = 4;
    uint32_t n_head_kv = 2;
    uint32_t n_ff = 128;
    uint32_t n_ctx_train = 8192;
    uint64_t seed = 42;
    bool with_chat_template = true;
    bool with_fim_tokens = true;
};

// Token ids in the tiny vocabulary: 0-255 are the 256 byte tokens, then the special tokens.
namespace tiny {
constexpr int32_t kEndOfText = 256;
constexpr int32_t kImStart = 257;
constexpr int32_t kImEnd = 258;
constexpr int32_t kFimPrefix = 259;
constexpr int32_t kFimMiddle = 260;
constexpr int32_t kFimSuffix = 261;
constexpr int32_t kFimPad = 262;
constexpr int32_t kRepoName = 263;
constexpr int32_t kFileSep = 264;
constexpr int32_t kVocabSize = 265;
}  // namespace tiny

// Writes the model; throws std::runtime_error on failure.
void write_tiny_model(const std::string& path, const TinyModelOptions& opt = {});

// Writes a LoRA adapter (rank `rank`) for the attention Q and V projections of a model written
// with the same options.
void write_tiny_lora(const std::string& path, const TinyModelOptions& opt = {}, uint32_t rank = 4, float alpha = 8.0f);

// The GPT-2 byte-to-unicode mapping llama.cpp's BPE tokenizer expects for byte tokens.
std::string byte_token_text(uint8_t byte);

}  // namespace opca::testing
