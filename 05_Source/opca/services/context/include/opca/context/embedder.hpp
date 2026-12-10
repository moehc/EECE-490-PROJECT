#pragma once
// Text to vectors. "service" calls opca-inferd's /v1/embeddings (documents at background priority,
// queries at normal priority, which inferd schedules above chat); "lexical" is a hashed bag of
// identifier sub-words, for CPU-only installs without an embedding model (weaker, but free).

#include "opca/context/config.hpp"

#include <memory>
#include <string>
#include <vector>

namespace opca::context {

class Embedder {
public:
    virtual ~Embedder() = default;
    // One normalised vector per text. query = true marks a search query (gets the query
    // instruction, interactive priority). Throws std::runtime_error when the service fails.
    virtual std::vector<std::vector<float>> embed(const std::vector<std::string>& texts, bool query) = 0;
    // Identifies model and dimensions; a change invalidates the stored vectors. Probes the service.
    virtual std::string signature() = 0;
    virtual int dims() = 0;
};

std::unique_ptr<Embedder> make_embedder(const Config& cfg);

// The lexical embedder on its own (tests, CPU fallback).
std::unique_ptr<Embedder> make_lexical_embedder(int dims);

// Identifier sub-words: "parseHttpHeader2" -> parse, http, header2; "MAX_BUFFER_LEN" -> max, buffer, len.
std::vector<std::string> subwords(std::string_view text);

// L2-normalises in place (no-op for a zero vector).
void normalize(std::vector<float>& v);

}  // namespace opca::context
