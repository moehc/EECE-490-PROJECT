#pragma once
// Shared fixtures for the test suites: temporary directories, the generated tiny models and
// configurations that use them.

#include <string>

namespace opca::testing {

class TempDir {
public:
    TempDir();
    ~TempDir();
    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;
    const std::string& path() const { return path_; }
    std::string file(const std::string& name) const { return path_ + "/" + name; }

private:
    std::string path_;
};

// Generated once per test process, removed at exit.
struct TinyFiles {
    std::string model;         // qwen2 with FIM tokens and a ChatML template
    std::string lora;          // LoRA adapter for `model`
    std::string model_no_fim;  // same, without FIM tokens
};
const TinyFiles& tiny_files();

struct TinyConfig {
    int slots = 2;
    int ctx_per_slot = 2048;
    int n_batch = 512;
    bool embed = true;          // add an embedding model
    bool lora = false;          // apply the LoRA adapter to the generation model
    std::string extra_toml;     // appended verbatim (e.g. [fim] or [engine] tables)
    std::string server_toml;    // body of the [server] table
};
std::string tiny_config_toml(const TinyConfig& c = {});

// A TCP port that was free a moment ago on 127.0.0.1.
int free_port();

std::string read_file(const std::string& path);
void write_file(const std::string& path, const std::string& content);

}  // namespace opca::testing
