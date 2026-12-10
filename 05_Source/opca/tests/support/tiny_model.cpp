#include "tiny_model.hpp"

#include <ggml.h>
#include <gguf.h>

#include <cstdio>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace opca::testing {
namespace {

constexpr int32_t kTokenNormal = 1;   // LLAMA_TOKEN_TYPE_NORMAL
constexpr int32_t kTokenControl = 3;  // LLAMA_TOKEN_TYPE_CONTROL

std::string utf8(uint32_t cp) {
    std::string s;
    if (cp < 0x80) {
        s += static_cast<char>(cp);
    } else if (cp < 0x800) {
        s += static_cast<char>(0xC0 | (cp >> 6));
        s += static_cast<char>(0x80 | (cp & 0x3F));
    } else {
        s += static_cast<char>(0xE0 | (cp >> 12));
        s += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        s += static_cast<char>(0x80 | (cp & 0x3F));
    }
    return s;
}

struct GgufDeleter {
    void operator()(gguf_context* g) const { gguf_free(g); }
};
struct GgmlDeleter {
    void operator()(ggml_context* c) const { ggml_free(c); }
};

class TensorWriter {
public:
    TensorWriter(gguf_context* g, size_t bytes, uint64_t seed) : g_(g), rng_(seed) {
        ggml_init_params p{bytes, nullptr, false};
        ctx_.reset(ggml_init(p));
        if (!ctx_) throw std::runtime_error("ggml_init failed");
    }
    enum class Fill { Random, Ones, Zeros };
    void add(const std::string& name, int64_t ne0, int64_t ne1, Fill fill, float stdev = 0.02f) {
        ggml_tensor* t = ne1 > 0 ? ggml_new_tensor_2d(ctx_.get(), GGML_TYPE_F32, ne0, ne1)
                                 : ggml_new_tensor_1d(ctx_.get(), GGML_TYPE_F32, ne0);
        ggml_set_name(t, name.c_str());
        auto* data = static_cast<float*>(t->data);
        const int64_t n = ggml_nelements(t);
        std::normal_distribution<float> dist(0.0f, stdev);
        for (int64_t i = 0; i < n; ++i) {
            data[i] = fill == Fill::Random ? dist(rng_) : fill == Fill::Ones ? 1.0f : 0.0f;
        }
        gguf_add_tensor(g_, t);
    }

private:
    gguf_context* g_;
    std::mt19937_64 rng_;
    std::unique_ptr<ggml_context, GgmlDeleter> ctx_;
};

size_t model_bytes(const TinyModelOptions& o) {
    const size_t e = o.n_embd, ff = o.n_ff, v = tiny::kVocabSize;
    const size_t kv = e / o.n_head * o.n_head_kv;
    const size_t per_layer = 2 * e + e * e + 2 * e * kv + e * e + e + 2 * kv + 3 * e * ff;
    return (e * v + e + o.n_layer * per_layer) * sizeof(float) + 64 * 1024 + 4 * 1024 * o.n_layer;
}

}  // namespace

std::string byte_token_text(uint8_t b) {
    // GPT-2 bytes_to_unicode: printable bytes map to themselves, the other 68 to U+0100 onwards.
    auto printable = [](int c) { return (c >= 33 && c <= 126) || (c >= 161 && c <= 172) || (c >= 174 && c <= 255); };
    if (printable(b)) return utf8(b);
    uint32_t n = 0;
    for (int c = 0; c < b; ++c) {
        if (!printable(c)) ++n;
    }
    return utf8(256 + n);
}

void write_tiny_model(const std::string& path, const TinyModelOptions& o) {
    std::unique_ptr<gguf_context, GgufDeleter> g(gguf_init_empty());
    gguf_context* ctx = g.get();
    gguf_set_val_str(ctx, "general.architecture", "qwen2");
    gguf_set_val_str(ctx, "general.name", "opca-tiny-test");
    gguf_set_val_u32(ctx, "general.file_type", 0);  // all F32
    gguf_set_val_u32(ctx, "qwen2.block_count", o.n_layer);
    gguf_set_val_u32(ctx, "qwen2.context_length", o.n_ctx_train);
    gguf_set_val_u32(ctx, "qwen2.embedding_length", o.n_embd);
    gguf_set_val_u32(ctx, "qwen2.feed_forward_length", o.n_ff);
    gguf_set_val_u32(ctx, "qwen2.attention.head_count", o.n_head);
    gguf_set_val_u32(ctx, "qwen2.attention.head_count_kv", o.n_head_kv);
    gguf_set_val_f32(ctx, "qwen2.attention.layer_norm_rms_epsilon", 1e-6f);
    gguf_set_val_f32(ctx, "qwen2.rope.freq_base", 1000000.0f);

    // Vocabulary: 256 byte tokens, then the Qwen2.5-Coder special tokens.
    std::vector<std::string> tokens;
    std::vector<int32_t> types;
    for (int b = 0; b < 256; ++b) {
        tokens.push_back(byte_token_text(static_cast<uint8_t>(b)));
        types.push_back(kTokenNormal);
    }
    for (const char* s : {"<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|fim_prefix|>", "<|fim_middle|>",
                          "<|fim_suffix|>", "<|fim_pad|>", "<|repo_name|>", "<|file_sep|>"}) {
        tokens.emplace_back(s);
        types.push_back(kTokenControl);
    }
    if (!o.with_fim_tokens) {
        // Rename the FIM tokens so llama.cpp does not detect them.
        for (int id = tiny::kFimPrefix; id <= tiny::kFileSep; ++id) tokens[static_cast<size_t>(id)] = "<|unused_" + std::to_string(id) + "|>";
    }
    std::vector<const char*> token_ptrs;
    for (const auto& t : tokens) token_ptrs.push_back(t.c_str());
    gguf_set_val_str(ctx, "tokenizer.ggml.model", "gpt2");
    gguf_set_val_str(ctx, "tokenizer.ggml.pre", "qwen2");
    gguf_set_arr_str(ctx, "tokenizer.ggml.tokens", token_ptrs.data(), token_ptrs.size());
    gguf_set_arr_data(ctx, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types.data(), types.size());
    const char* no_merges[1] = {""};
    gguf_set_arr_str(ctx, "tokenizer.ggml.merges", no_merges, 0);
    gguf_set_val_u32(ctx, "tokenizer.ggml.bos_token_id", tiny::kEndOfText);
    gguf_set_val_u32(ctx, "tokenizer.ggml.eos_token_id", tiny::kEndOfText);
    gguf_set_val_u32(ctx, "tokenizer.ggml.padding_token_id", tiny::kEndOfText);
    gguf_set_val_bool(ctx, "tokenizer.ggml.add_bos_token", false);
    if (o.with_fim_tokens) {
        gguf_set_val_u32(ctx, "tokenizer.ggml.fim_pre_token_id", tiny::kFimPrefix);
        gguf_set_val_u32(ctx, "tokenizer.ggml.fim_suf_token_id", tiny::kFimSuffix);
        gguf_set_val_u32(ctx, "tokenizer.ggml.fim_mid_token_id", tiny::kFimMiddle);
        gguf_set_val_u32(ctx, "tokenizer.ggml.fim_pad_token_id", tiny::kFimPad);
        gguf_set_val_u32(ctx, "tokenizer.ggml.fim_rep_token_id", tiny::kRepoName);
        gguf_set_val_u32(ctx, "tokenizer.ggml.fim_sep_token_id", tiny::kFileSep);
    }
    if (o.with_chat_template) {
        gguf_set_val_str(ctx, "tokenizer.chat_template",
                         "{% for message in messages %}{{'<|im_start|>' + message['role'] + '\n' + message['content'] + "
                         "'<|im_end|>' + '\n'}}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' "
                         "}}{% endif %}");
    }

    const int64_t e = o.n_embd;
    const int64_t kv = static_cast<int64_t>(o.n_embd / o.n_head * o.n_head_kv);
    const int64_t ff = o.n_ff;
    TensorWriter w(ctx, model_bytes(o), o.seed);
    using F = TensorWriter::Fill;
    w.add("token_embd.weight", e, tiny::kVocabSize, F::Random, 1.0f);
    w.add("output_norm.weight", e, 0, F::Ones);
    for (uint32_t i = 0; i < o.n_layer; ++i) {
        const std::string b = "blk." + std::to_string(i) + ".";
        w.add(b + "attn_norm.weight", e, 0, F::Ones);
        w.add(b + "attn_q.weight", e, e, F::Random, 0.2f);
        w.add(b + "attn_q.bias", e, 0, F::Zeros);
        w.add(b + "attn_k.weight", e, kv, F::Random, 0.2f);
        w.add(b + "attn_k.bias", kv, 0, F::Zeros);
        w.add(b + "attn_v.weight", e, kv, F::Random, 0.2f);
        w.add(b + "attn_v.bias", kv, 0, F::Zeros);
        w.add(b + "attn_output.weight", e, e, F::Random, 0.2f);
        w.add(b + "ffn_norm.weight", e, 0, F::Ones);
        w.add(b + "ffn_gate.weight", e, ff, F::Random, 0.2f);
        w.add(b + "ffn_up.weight", e, ff, F::Random, 0.2f);
        w.add(b + "ffn_down.weight", ff, e, F::Random, 0.2f);
    }
    if (!gguf_write_to_file(ctx, path.c_str(), false)) throw std::runtime_error("cannot write " + path);
}

void write_tiny_lora(const std::string& path, const TinyModelOptions& o, uint32_t rank, float alpha) {
    std::unique_ptr<gguf_context, GgufDeleter> g(gguf_init_empty());
    gguf_context* ctx = g.get();
    gguf_set_val_str(ctx, "general.architecture", "qwen2");
    gguf_set_val_str(ctx, "general.type", "adapter");
    gguf_set_val_str(ctx, "general.name", "opca-tiny-test-lora");
    gguf_set_val_str(ctx, "adapter.type", "lora");
    gguf_set_val_f32(ctx, "adapter.lora.alpha", alpha);
    const int64_t e = o.n_embd;
    const int64_t kv = static_cast<int64_t>(o.n_embd / o.n_head * o.n_head_kv);
    const int64_t r = rank;
    TensorWriter w(ctx, static_cast<size_t>(o.n_layer * 4 * (e + kv) * r) * sizeof(float) + 64 * 1024, o.seed + 1);
    using F = TensorWriter::Fill;
    for (uint32_t i = 0; i < o.n_layer; ++i) {
        const std::string b = "blk." + std::to_string(i) + ".";
        // lora_a: [ne0 of the base tensor, rank]; lora_b: [rank, ne1 of the base tensor]
        w.add(b + "attn_q.weight.lora_a", e, r, F::Random, 0.5f);
        w.add(b + "attn_q.weight.lora_b", r, e, F::Random, 0.5f);
        w.add(b + "attn_v.weight.lora_a", e, r, F::Random, 0.5f);
        w.add(b + "attn_v.weight.lora_b", r, kv, F::Random, 0.5f);
    }
    if (!gguf_write_to_file(ctx, path.c_str(), false)) throw std::runtime_error("cannot write " + path);
}

}  // namespace opca::testing
