#include "test_env.hpp"

#include "tiny_model.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>

namespace opca::testing {

namespace fs = std::filesystem;

TempDir::TempDir() {
    std::random_device rd;
    for (int attempt = 0; attempt < 16; ++attempt) {
        const auto candidate = fs::temp_directory_path() / ("opca-test-" + std::to_string(rd()));
        std::error_code ec;
        if (fs::create_directory(candidate, ec)) {
            path_ = candidate.string();
            return;
        }
    }
    throw std::runtime_error("cannot create a temporary directory");
}

TempDir::~TempDir() {
    std::error_code ec;
    fs::remove_all(path_, ec);
}

const TinyFiles& tiny_files() {
    static std::unique_ptr<TempDir> dir;
    static TinyFiles files = [] {
        dir = std::make_unique<TempDir>();
        TinyFiles f;
        f.model = dir->file("tiny.gguf");
        f.lora = dir->file("tiny-lora.gguf");
        f.model_no_fim = dir->file("tiny-nofim.gguf");
        write_tiny_model(f.model);
        write_tiny_lora(f.lora);
        TinyModelOptions no_fim;
        no_fim.with_fim_tokens = false;
        write_tiny_model(f.model_no_fim, no_fim);
        return f;
    }();
    return files;
}

std::string tiny_config_toml(const TinyConfig& c) {
    const auto& f = tiny_files();
    std::ostringstream o;
    o << "log_level = \"warn\"\n";
    o << "[server]\nhost = \"127.0.0.1\"\nport = 0\nthreads = 8\n" << c.server_toml << "\n";
    o << "[security]\nseccomp = \"off\"\n";
    o << c.extra_toml << "\n";
    o << "[[models]]\nid = \"tiny\"\nroles = [\"fim\", \"chat\"]\npath = \"" << f.model << "\"\n"
      << "slots = " << c.slots << "\nctx_per_slot = " << c.ctx_per_slot << "\nn_batch = " << c.n_batch
      << "\nn_ubatch = " << c.n_batch << "\nkv_type = \"f16\"\nthreads = 2\n";
    if (c.lora) o << "[[models.lora]]\npath = \"" << f.lora << "\"\nscale = 1.0\n";
    if (c.embed) {
        o << "[[models]]\nid = \"tiny-embed\"\nroles = [\"embed\"]\nembedding = true\npath = \"" << f.model << "\"\n"
          << "slots = 4\nctx_per_slot = 512\nn_batch = 512\nn_ubatch = 512\nmax_input_tokens = 512\n"
          << "kv_type = \"f16\"\nthreads = 2\n";
    }
    return o.str();
}

int free_port() {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) throw std::runtime_error("socket() failed");
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    socklen_t len = sizeof addr;
    if (::bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof addr) != 0 ||
        ::getsockname(fd, reinterpret_cast<sockaddr*>(&addr), &len) != 0) {
        ::close(fd);
        throw std::runtime_error("cannot find a free port");
    }
    const int port = ntohs(addr.sin_port);
    ::close(fd);
    return port;
}

std::string read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot read " + path);
    std::stringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

void write_file(const std::string& path, const std::string& content) {
    std::ofstream out(path, std::ios::binary);
    out << content;
    if (!out) throw std::runtime_error("cannot write " + path);
}

}  // namespace opca::testing
