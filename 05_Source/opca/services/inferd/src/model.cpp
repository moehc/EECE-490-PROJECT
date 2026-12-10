#include "opca/inferd/model.hpp"

#include "opca/common/log.hpp"

#include <algorithm>
#include <stdexcept>
#include <thread>

namespace opca::inferd {
namespace {

ggml_type kv_type(const std::string& name) {
    if (name == "f16") return GGML_TYPE_F16;
    if (name == "q4_0") return GGML_TYPE_Q4_0;
    return GGML_TYPE_Q8_0;
}

llama_flash_attn_type flash_attn(const std::string& name) {
    if (name == "on") return LLAMA_FLASH_ATTN_TYPE_ENABLED;
    if (name == "off") return LLAMA_FLASH_ATTN_TYPE_DISABLED;
    return LLAMA_FLASH_ATTN_TYPE_AUTO;
}

enum llama_pooling_type pooling(const std::string& name) {
    if (name == "mean") return LLAMA_POOLING_TYPE_MEAN;
    if (name == "cls") return LLAMA_POOLING_TYPE_CLS;
    return LLAMA_POOLING_TYPE_LAST;
}

}  // namespace

Model::Model(const ModelConfig& cfg) : cfg_(cfg) {
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = cfg_.n_gpu_layers;
    model_ = llama_model_load_from_file(cfg_.path.c_str(), mp);
    if (!model_) {
        throw std::runtime_error("failed to load model '" + cfg_.id + "' from " + cfg_.path);
    }
    vocab_ = llama_model_get_vocab(model_);

    auto cp = llama_context_default_params();
    const int threads = cfg_.threads > 0 ? cfg_.threads : std::max(1u, std::thread::hardware_concurrency());
    cp.n_ctx = static_cast<uint32_t>(cfg_.slots * cfg_.ctx_per_slot);
    cp.n_seq_max = static_cast<uint32_t>(cfg_.slots);
    cp.n_batch = static_cast<uint32_t>(cfg_.n_batch);
    // Pooled embeddings need each input inside one physical batch.
    cp.n_ubatch = static_cast<uint32_t>(cfg_.embedding ? cfg_.n_batch : cfg_.n_ubatch);
    cp.n_threads = threads;
    cp.n_threads_batch = threads;
    cp.kv_unified = false;
    cp.no_perf = true;
    cp.flash_attn_type = flash_attn(cfg_.flash_attn);
    cp.type_k = kv_type(cfg_.kv_type);
    // A quantized V cache needs flash attention; fall back to f16 for V when it is switched off.
    cp.type_v = (cfg_.flash_attn == "off" && cfg_.kv_type != "f16") ? GGML_TYPE_F16 : kv_type(cfg_.kv_type);
    if (cfg_.embedding) {
        cp.embeddings = true;
        cp.pooling_type = pooling(cfg_.pooling);
    }
    ctx_ = llama_init_from_model(model_, cp);
    if (!ctx_ && cfg_.flash_attn == "auto" && cp.type_v != GGML_TYPE_F16) {
        // A quantized V cache needs flash attention; if "auto" turned it off on this device, keep V in f16.
        OPCA_LOG_WARN("model", "model %s: context with a %s V cache failed; retrying with an f16 V cache",
                      cfg_.id.c_str(), cfg_.kv_type.c_str());
        cp.type_v = GGML_TYPE_F16;
        ctx_ = llama_init_from_model(model_, cp);
    }
    if (!ctx_) {
        llama_model_free(model_);
        model_ = nullptr;
        throw std::runtime_error("failed to create a context for model '" + cfg_.id +
                                 "': see the llama.cpp error above (kv_type not supported by this model, or "
                                 "not enough memory for slots x ctx_per_slot)");
    }
    n_ctx_slot_ = static_cast<int>(llama_n_ctx_seq(ctx_));
    if (n_ctx_slot_ < cfg_.ctx_per_slot) {
        OPCA_LOG_WARN("model", "model %s: context per slot is %d, not the configured %d", cfg_.id.c_str(), n_ctx_slot_,
                      cfg_.ctx_per_slot);
    }

    if (!cfg_.lora.empty()) {
        std::vector<float> scales;
        for (const auto& l : cfg_.lora) {
            auto* adapter = llama_adapter_lora_init(model_, l.path.c_str());
            if (!adapter) {
                throw std::runtime_error("failed to load LoRA adapter " + l.path + " for model '" + cfg_.id + "'");
            }
            loras_.push_back(adapter);
            scales.push_back(l.scale);
        }
        if (llama_set_adapters_lora(ctx_, loras_.data(), loras_.size(), scales.data()) != 0) {
            throw std::runtime_error("failed to apply LoRA adapters to model '" + cfg_.id + "'");
        }
    }

    if (const char* tmpl = llama_model_chat_template(model_, nullptr)) {
        chat_template_ = tmpl;
    }
    if (!cfg_.chat_template.empty()) {
        chat_template_ = cfg_.chat_template;
    }
    OPCA_LOG_INFO("model", "loaded %s: %s, %.2f GB, %d slots x %d tokens, kv=%s, lora=%zu", cfg_.id.c_str(),
                  description().c_str(), static_cast<double>(size_bytes()) / 1e9, cfg_.slots, n_ctx_slot_,
                  cfg_.kv_type.c_str(), loras_.size());
}

Model::~Model() {
    if (ctx_) llama_free(ctx_);
    for (auto* a : loras_) llama_adapter_lora_free(a);
    if (model_) llama_model_free(model_);
}

bool Model::has_role(std::string_view role) const {
    return std::find(cfg_.roles.begin(), cfg_.roles.end(), role) != cfg_.roles.end();
}

int Model::n_embd() const { return llama_model_n_embd(model_); }

std::vector<Token> Model::tokenize(std::string_view text, bool add_special, bool parse_special) const {
    std::vector<Token> out(text.size() + 8);
    int32_t n = llama_tokenize(vocab_, text.data(), static_cast<int32_t>(text.size()), out.data(),
                               static_cast<int32_t>(out.size()), add_special, parse_special);
    if (n < 0) {
        if (n == INT32_MIN) throw std::invalid_argument("input too large to tokenize");
        out.resize(static_cast<size_t>(-n));
        n = llama_tokenize(vocab_, text.data(), static_cast<int32_t>(text.size()), out.data(),
                           static_cast<int32_t>(out.size()), add_special, parse_special);
        if (n < 0) throw std::runtime_error("tokenization failed");
    }
    out.resize(static_cast<size_t>(n));
    return out;
}

std::string Model::piece(Token token) const {
    char buf[64];
    int32_t n = llama_token_to_piece(vocab_, token, buf, sizeof buf, 0, false);
    if (n >= 0) return std::string(buf, static_cast<size_t>(n));
    std::string big(static_cast<size_t>(-n), '\0');
    n = llama_token_to_piece(vocab_, token, big.data(), static_cast<int32_t>(big.size()), 0, false);
    if (n < 0) return {};
    big.resize(static_cast<size_t>(n));
    return big;
}

bool Model::is_eog(Token token) const { return llama_vocab_is_eog(vocab_, token); }

FimSpecial Model::fim_special() const {
    FimSpecial s;
    s.pre = llama_vocab_fim_pre(vocab_);
    s.suf = llama_vocab_fim_suf(vocab_);
    s.mid = llama_vocab_fim_mid(vocab_);
    s.rep = llama_vocab_fim_rep(vocab_);
    s.sep = llama_vocab_fim_sep(vocab_);
    s.bos = llama_vocab_bos(vocab_);
    s.add_bos = llama_vocab_get_add_bos(vocab_);
    return s;
}

std::string Model::format_chat(const std::vector<ChatMessage>& messages) const {
    if (chat_template_.empty()) {
        throw std::invalid_argument("model '" + cfg_.id + "' has no chat template");
    }
    std::vector<llama_chat_message> msgs;
    msgs.reserve(messages.size());
    size_t total = 0;
    for (const auto& m : messages) {
        msgs.push_back({m.role.c_str(), m.content.c_str()});
        total += m.role.size() + m.content.size();
    }
    std::string buf(total * 2 + 256, '\0');
    int32_t n = llama_chat_apply_template(chat_template_.c_str(), msgs.data(), msgs.size(), true, buf.data(),
                                          static_cast<int32_t>(buf.size()));
    if (n > static_cast<int32_t>(buf.size())) {
        buf.resize(static_cast<size_t>(n));
        n = llama_chat_apply_template(chat_template_.c_str(), msgs.data(), msgs.size(), true, buf.data(),
                                      static_cast<int32_t>(buf.size()));
    }
    if (n < 0) {
        throw std::invalid_argument("the chat template of model '" + cfg_.id + "' is not supported");
    }
    buf.resize(static_cast<size_t>(n));
    return buf;
}

std::string Model::description() const {
    char buf[256];
    const int32_t n = llama_model_desc(model_, buf, sizeof buf);
    return n > 0 ? std::string(buf, static_cast<size_t>(std::min<int32_t>(n, sizeof buf - 1))) : std::string();
}

uint64_t Model::size_bytes() const { return llama_model_size(model_); }
uint64_t Model::n_params() const { return llama_model_n_params(model_); }

}  // namespace opca::inferd
