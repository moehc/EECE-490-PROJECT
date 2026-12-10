// opca-tiny-model: writes the random-weight test model (and optionally its LoRA adapter) so the
// services can be smoke-tested end to end — containers, gateway, IDE wiring — without real weights.
//   opca-tiny-model <model.gguf> [<lora.gguf>]

#include "tiny_model.hpp"

#include <cstdio>
#include <exception>

int main(int argc, char** argv) {
    if (argc < 2 || argc > 3) {
        std::fputs("usage: opca-tiny-model <model.gguf> [<lora.gguf>]\n", stderr);
        return 2;
    }
    try {
        opca::testing::write_tiny_model(argv[1]);
        if (argc == 3) opca::testing::write_tiny_lora(argv[2]);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "opca-tiny-model: %s\n", e.what());
        return 1;
    }
}
