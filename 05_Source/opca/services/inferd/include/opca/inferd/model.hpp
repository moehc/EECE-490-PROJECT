#pragma once
// One loaded GGUF model and its llama.cpp context. Tokenization helpers are thread-safe (they only
// touch the vocabulary); everything that uses the context belongs to the engine thread.

#include "opca/inferd/config.hpp"
#include "opca/inferd/fim.hpp"

#include <llama.h>

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace opca::inferd {

struct ChatMessage {
    std::string role;
    std::string content;
};

class Model {
public:
    // Loads the model, applies LoRA adapters and creates the context. Throws std::runtime_error.
    explicit Model(const ModelConfig& cfg);
    ~Model();
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;

    const ModelConfig& config() const { return cfg_; }
    const std::string& id() const { return cfg_.id; }
    bool has_role(std::string_view role) const;
    bool embedding() const { return cfg_.embedding; }

    llama_context* ctx() const { return ctx_; }
    const llama_vocab* vocab() const { return vocab_; }

    int n_slots() const { return cfg_.slots; }
    int n_ctx_slot() const { return n_ctx_slot_; }
    int n_batch() const { return cfg_.n_batch; }
    int n_embd() const;

    std::vector<Token> tokenize(std::string_view text, bool add_special, bool parse_special) const;
    std::string piece(Token token) const;  // control tokens render as ""
    bool is_eog(Token token) const;
    FimSpecial fim_special() const;
    bool has_chat_template() const { return !chat_template_.empty(); }
    // Formats messages with the model's chat template and appends the assistant prefix.
    // Throws std::invalid_argument if the template is missing or unsupported.
    std::string format_chat(const std::vector<ChatMessage>& messages) const;

    std::string description() const;
    uint64_t size_bytes() const;
    uint64_t n_params() const;

private:
    ModelConfig cfg_;
    llama_model* model_ = nullptr;
    llama_context* ctx_ = nullptr;
    const llama_vocab* vocab_ = nullptr;
    std::vector<llama_adapter_lora*> loras_;
    std::string chat_template_;
    int n_ctx_slot_ = 0;
};

}  // namespace opca::inferd
