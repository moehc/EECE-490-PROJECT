// Context engine units: configuration, chunking, filters, the lexical embedder, the vector store,
// FIM anchors and prompt assembly.

#include "opca/context/chunker.hpp"
#include "opca/context/config.hpp"
#include "opca/context/embedder.hpp"
#include "opca/context/retriever.hpp"
#include "opca/context/store.hpp"
#include "opca/secrets/secrets.hpp"
#include "test_env.hpp"

#include <gtest/gtest.h>

#include <filesystem>
#include <sstream>
#include <thread>

namespace {

using namespace opca::context;
using json = nlohmann::json;
using opca::testing::TempDir;

// ---- configuration ----

TEST(ContextConfig, DefaultsAndRepos) {
    const Config c = parse_config(R"(
[index]
dir = "idx"
[[repos]]
name = "core"
path = "/srv/opca/mirrors/core.git"
ref = "refs/heads/main"
[[repos]]
name = "tools"
path = "src/tools"
kind = "dir"
[access]
default = "all"
[access.users]
contractor = ["tools"]
)",
                                  "/etc/opca");
    EXPECT_EQ(c.index.dir, "/etc/opca/idx");
    ASSERT_EQ(c.repos.size(), 2u);
    EXPECT_EQ(c.repos[1].path, "/etc/opca/src/tools");
    EXPECT_EQ(c.repos[1].kind, "dir");
    EXPECT_EQ(c.repos_for("alice"), (std::vector<std::string>{"core", "tools"}));
    EXPECT_EQ(c.repos_for("contractor"), (std::vector<std::string>{"tools"}));
    EXPECT_FALSE(c.index.extensions.empty());
    EXPECT_EQ(c.embeddings.kind, "service");
    EXPECT_EQ(c.sandbox, opca::sandbox::Mode::Required);
}

TEST(ContextConfig, RejectsBadValues) {
    EXPECT_THROW(parse_config("[[repos]]\nname = \"a b\"\npath = \"/x\"\n"), ConfigError);
    EXPECT_THROW(parse_config("[[repos]]\nname = \"a\"\npath = \"/x\"\nref = \"--upload-pack=evil\"\n"), ConfigError);
    EXPECT_THROW(parse_config("[[repos]]\nname = \"a\"\npath = \"/x\"\n[[repos]]\nname = \"a\"\npath = \"/y\"\n"), ConfigError);
    EXPECT_THROW(parse_config("[[repos]]\nname = \"a\"\npath = \"/x\"\nkind = \"svn\"\n"), ConfigError);
    EXPECT_THROW(parse_config("[budgets]\nfim_tokens = 4096\nfim_total_extra_tokens = 2048\n"), ConfigError);
    EXPECT_THROW(parse_config("[access.users]\nbob = [\"nope\"]\n"), ConfigError);
    EXPECT_THROW(parse_config("[embeddings]\nkind = \"magic\"\n"), ConfigError);
    EXPECT_THROW(parse_config("[chunking]\nmax_chunk_tokens = 8\n"), ConfigError);
    EXPECT_THROW(parse_config("[mystery]\n"), ConfigError);
    const Config none = parse_config("[[repos]]\nname = \"a\"\npath = \"/x\"\n[access]\ndefault = \"none\"\n");
    EXPECT_TRUE(none.repos_for("anyone").empty());
}

// ---- chunking ----

const char* kCpp = R"(#pragma once
#include <string>
#include <vector>

namespace net {

// Parses an HTTP header line.
// Returns false on malformed input.
bool parse_header(const std::string& line, std::string& name, std::string& value) {
    auto colon = line.find(':');
    if (colon == std::string::npos) return false;
    name = line.substr(0, colon);
    value = line.substr(colon + 1);
    return true;
}

class Connection {
public:
    explicit Connection(int fd) : fd_(fd) {}
    int read(char* buf, int n);
private:
    int fd_;
};

}  // namespace net
)";

struct ChunkerFixture : ::testing::Test {
    Config cfg;
    std::unique_ptr<Tokenizer> tok = make_tokenizer({});
    std::vector<Chunk> run(const std::string& path, const std::string& text, int max_tokens = 384) {
        cfg.chunking.max_chunk_tokens = max_tokens;
        cfg.chunking.min_chunk_tokens = 4;
        Chunker c(cfg.chunking, *tok);
        return c.chunk(path, text);
    }
    static std::string lines_of(const std::string& text, int a, int b) {
        std::istringstream in(text);
        std::string line, out;
        for (int i = 1; std::getline(in, line); ++i) {
            if (i >= a && i <= b) out += (out.empty() ? "" : "\n") + line;
        }
        return out;
    }
};

TEST_F(ChunkerFixture, SmallFileIsOneChunkWithItsDefinitions) {
    const auto chunks = run("src/net.hpp", kCpp);
    ASSERT_EQ(chunks.size(), 1u);
    EXPECT_EQ(chunks[0].start_line, 1);
    EXPECT_EQ(chunks[0].kind, "namespace_definition");
    EXPECT_EQ(chunks[0].symbol, "net");
}

TEST_F(ChunkerFixture, LargeUnitsAreOpenedAlongSyntax) {
    for (int limit : {64, 110}) {
        const auto chunks = run("src/net.hpp", kCpp, limit);
        ASSERT_GE(chunks.size(), 2u) << limit;
        bool signature_with_comment = false, body_end = false, found_class = false;
        for (const auto& c : chunks) {
            EXPECT_EQ(c.text, lines_of(kCpp, c.start_line, c.end_line)) << "chunk text must be exact file lines";
            if (c.symbol.find("parse_header") != std::string::npos) {
                // The comment above the function travels with its signature.
                signature_with_comment |= c.text.find("// Parses an HTTP header line.") != std::string::npos &&
                                          c.text.find("bool parse_header(") != std::string::npos;
                body_end |= c.text.find("return true;") != std::string::npos;
            }
            if (c.symbol.find("Connection") != std::string::npos) found_class = true;
        }
        EXPECT_TRUE(signature_with_comment) << limit;
        EXPECT_TRUE(body_end) << limit;
        EXPECT_TRUE(found_class) << limit;
    }
}

TEST_F(ChunkerFixture, OversizedFunctionsSplitIntoPiecesUnderTheLimit) {
    std::string body = "int big(int x) {\n";
    for (int i = 0; i < 200; ++i) body += "    x = x * " + std::to_string(i) + " + compute_something(x, " + std::to_string(i) + ");\n";
    body += "    return x;\n}\n";
    const auto chunks = run("big.cpp", body, 128);
    ASSERT_GT(chunks.size(), 5u);
    for (const auto& c : chunks) {
        EXPECT_LE(c.tokens, 128 + 40) << c.start_line;  // a single statement may overshoot a little
        EXPECT_EQ(c.symbol, "big");
    }
    EXPECT_EQ(chunks.front().start_line, 1);
    EXPECT_GE(chunks.back().end_line, 201);
}

TEST_F(ChunkerFixture, PythonJavaScriptAndTypeScript) {
    const std::string py =
        "import os\n\nclass Store:\n    \"\"\"Stores things.\"\"\"\n\n    def __init__(self, path):\n        self.path = path\n\n"
        "    def get(self, key):\n        with open(os.path.join(self.path, key)) as f:\n            return f.read()\n\n"
        "def main():\n    s = Store('/tmp')\n    print(s.get('x'))\n";
    auto c = run("store.py", py, 40);
    ASSERT_GE(c.size(), 2u);
    bool get = false;
    for (const auto& k : c) get = get || k.symbol.find("get") != std::string::npos;
    EXPECT_TRUE(get);

    const std::string js = "export function add(a, b) {\n  return a + b;\n}\n\nexport class Box {\n  constructor(v) { this.v = v; }\n"
                           "  get value() { return this.v; }\n}\n\nconst twice = (x) => x * 2;\n";
    c = run("lib.js", js);
    ASSERT_EQ(c.size(), 1u);
    EXPECT_NE(c[0].symbol.find("add"), std::string::npos);

    const std::string ts = "interface User { id: number; name: string }\n\nexport function greet(u: User): string {\n"
                           "  return `hello ${u.name}`;\n}\n";
    c = run("greet.ts", ts);
    ASSERT_EQ(c.size(), 1u);
    EXPECT_NE(c[0].symbol.find("User"), std::string::npos);
    EXPECT_NE(c[0].symbol.find("greet"), std::string::npos);
}

TEST_F(ChunkerFixture, OtherLanguagesUseOverlappingLineWindows) {
    std::string go;
    for (int i = 0; i < 150; ++i) go += "func f" + std::to_string(i) + "() int { return " + std::to_string(i) + " }\n";
    cfg.chunking.window_lines = 40;
    cfg.chunking.overlap_lines = 5;
    const auto c = run("main.go", go, 1000);
    ASSERT_GE(c.size(), 4u);
    EXPECT_EQ(c[0].kind, "window");
    EXPECT_EQ(c[0].start_line, 1);
    EXPECT_EQ(c[0].end_line, 40);
    EXPECT_EQ(c[1].start_line, 36);  // 5 lines of overlap
    EXPECT_EQ(c.back().end_line, 150);
}

TEST_F(ChunkerFixture, EmptyAndTinyFiles) {
    EXPECT_TRUE(run("a.cpp", "").empty());
    EXPECT_TRUE(run("a.cpp", "\n\n   \n").empty());
    cfg.chunking.min_chunk_tokens = 50;
    Chunker strict(cfg.chunking, *tok);
    EXPECT_TRUE(strict.chunk("a.hpp", "#pragma once\n").empty());
}

TEST(ContextFilters, PathsBinaryAndGenerated) {
    Config c;
    c.index.extensions = default_extensions();
    c.index.exclude_dirs = default_exclude_dirs();
    EXPECT_TRUE(wanted_path("src/net/http.cpp", c.index));
    EXPECT_TRUE(wanted_path("tools/build.py", c.index));
    EXPECT_FALSE(wanted_path("third_party/zlib/inflate.c", c.index));
    EXPECT_FALSE(wanted_path("web/node_modules/x/index.js", c.index));
    EXPECT_FALSE(wanted_path("docs/readme.md", c.index));
    EXPECT_FALSE(wanted_path("proto/api.pb.cc", c.index));
    EXPECT_FALSE(wanted_path("static/app.min.js", c.index));
    EXPECT_TRUE(looks_binary(std::string("ab\0cd", 5)));
    EXPECT_FALSE(looks_binary("int main() {}"));
    EXPECT_TRUE(looks_generated("x.cpp", "// Code generated by protoc. DO NOT EDIT.\nint x;"));
    EXPECT_TRUE(looks_generated("x.js", std::string(6000, 'a')));
    EXPECT_FALSE(looks_generated("x.cpp", "int main() { return 0; }\n"));
    EXPECT_EQ(language_for("a/b.CPP"), Lang::Cpp);
    EXPECT_EQ(language_for("a/b.h"), Lang::Cpp);
    EXPECT_EQ(language_for("Makefile"), Lang::Other);
}

TEST(ContextSecrets, RedactionKeepsLineNumbers) {
    const std::string text = "a\n-----BEGIN PRIVATE KEY-----\nAAAA\nBBBB\n-----END PRIVATE KEY-----\nint after = 1;\n";
    const auto red = opca::secrets::redact_all(text, nullptr, true);
    EXPECT_EQ(std::count(red.begin(), red.end(), '\n'), std::count(text.begin(), text.end(), '\n'));
    EXPECT_NE(red.find("<redacted:private_key>"), std::string::npos);
    EXPECT_EQ(red.find("AAAA"), std::string::npos);
}

// ---- embeddings ----

TEST(ContextEmbedder, SubwordsAndLexicalSimilarity) {
    EXPECT_EQ(subwords("parseHttpHeader2(MAX_BUFFER_LEN)"),
              (std::vector<std::string>{"parse", "http", "header2", "max", "buffer", "len"}));
    EXPECT_EQ(subwords("HTTPServer"), (std::vector<std::string>{"http", "server"}));
    auto e = make_lexical_embedder(512);
    const auto v = e->embed({"parse the http header line", "parseHttpHeader(line)", "compute matrix determinant"}, false);
    auto dot = [](const std::vector<float>& a, const std::vector<float>& b) {
        double d = 0;
        for (size_t i = 0; i < a.size(); ++i) d += static_cast<double>(a[i]) * b[i];
        return d;
    };
    EXPECT_NEAR(dot(v[0], v[0]), 1.0, 1e-5);
    EXPECT_GT(dot(v[0], v[1]), dot(v[0], v[2]));
    EXPECT_EQ(e->dims(), 512);
}

// ---- store ----

NewChunk chunk_of(Embedder& e, const std::string& path, const std::string& text, int line = 1) {
    NewChunk c;
    c.start_line = line;
    c.end_line = line + 1;
    c.text = text;
    c.tokens = static_cast<int>(text.size() / 3 + 1);
    c.symbol = "sym";
    c.kind = "function_definition";
    c.hash = embedding_hash(path + "\n" + text);
    c.vector = e.embed({path + "\n" + text}, false).at(0);
    return c;
}

TEST(ContextStore, SearchFiltersByRepoAndSurvivesReopen) {
    TempDir dir;
    auto e = make_lexical_embedder(256);
    {
        Store s(dir.path(), "lexical-v2", 256);
        s.replace_file("core", "net/http.cpp", "blob1",
                       {chunk_of(*e, "net/http.cpp", "bool parse_header(line, name, value)"),
                        chunk_of(*e, "net/http.cpp", "void send_response(socket, status, body)", 10)});
        s.replace_file("secret-repo", "crypto/aes.cpp", "blob2", {chunk_of(*e, "crypto/aes.cpp", "void aes_encrypt_block(key, block)")});
        s.set_repo_commit("core", "abc");
        const auto q = e->embed({"parse header"}, true).at(0);
        auto hits = s.search(q, 5, {"core"});
        ASSERT_FALSE(hits.empty());
        EXPECT_EQ(hits[0].chunk.path, "net/http.cpp");
        EXPECT_NE(hits[0].chunk.text.find("parse_header"), std::string::npos);
        for (const auto& h : hits) EXPECT_EQ(h.chunk.repo, "core");
        EXPECT_TRUE(s.search(e->embed({"aes encrypt"}, true).at(0), 5, {"core"}).size() <= 2);
        for (const auto& h : s.search(e->embed({"aes encrypt"}, true).at(0), 5, {"core"})) EXPECT_NE(h.chunk.repo, "secret-repo");
        EXPECT_EQ(s.search(q, 5, {}).size(), 0u);
        s.save();
    }
    Store again(dir.path(), "lexical-v2", 256);
    EXPECT_EQ(again.repo_commit("core"), "abc");
    EXPECT_EQ(again.file_blobs("core").at("net/http.cpp"), "blob1");
    EXPECT_EQ(again.stats().chunks, 3u);
    EXPECT_EQ(again.stats().graph_elements, 3u);  // loaded, not rebuilt
    EXPECT_TRUE(again.cached_vector(embedding_hash("net/http.cpp\nbool parse_header(line, name, value)")).has_value());
    EXPECT_FALSE(again.search(e->embed({"parse header"}, true).at(0), 3, {"core"}).empty());
}

TEST(ContextStore, ReplaceRemoveCompactAndModelChange) {
    TempDir dir;
    auto e = make_lexical_embedder(128);
    Store s(dir.path(), "lexical-v2", 128);
    for (int i = 0; i < 10; ++i) {
        s.replace_file("r", "f" + std::to_string(i) + ".cpp", "b" + std::to_string(i), {chunk_of(*e, "f.cpp", "int fn" + std::to_string(i) + "()")});
    }
    s.replace_file("r", "f0.cpp", "b0-new", {chunk_of(*e, "f.cpp", "int changed_fn()")});
    for (int i = 1; i < 6; ++i) s.remove_file("r", "f" + std::to_string(i) + ".cpp");
    auto st = s.stats();
    EXPECT_EQ(st.chunks, 5u);
    EXPECT_EQ(st.graph_deleted, 6u);
    EXPECT_TRUE(s.maybe_compact(0.25));
    st = s.stats();
    EXPECT_EQ(st.graph_deleted, 0u);
    EXPECT_EQ(st.graph_elements, 5u);
    EXPECT_EQ(st.vectors, 5u);  // unused vectors dropped
    EXPECT_FALSE(s.search(e->embed({"changed fn"}, true).at(0), 1, {"r"}).empty());
    s.set_repo_commit("r", "c1");
    s.save();
    // A different embedding model: everything is dropped and re-indexed from scratch.
    Store other(dir.path(), "service:qwen3-embedding", 128);
    EXPECT_EQ(other.stats().chunks, 0u);
    EXPECT_EQ(other.repo_commit("r"), "");
    EXPECT_THROW(Store(dir.path(), "x", 0), std::invalid_argument);
}

// ---- retrieval helpers ----

TEST(ContextFim, AnchorIsTheInnermostEnclosingHeader) {
    EXPECT_EQ(fim_anchor("int x = 1;\nint y"), "");
    EXPECT_EQ(fim_anchor("void f(int a) {\n    int b = a;\n    retu"), "void f(int a) {");
    EXPECT_EQ(fim_anchor("void f(int a)\n{\n    int b = a;\n    "), "void f(int a)");
    EXPECT_EQ(fim_anchor("class A:\n    def m(self):\n        x = 1\n        "), "def m(self):");
    EXPECT_EQ(fim_anchor("class A {\n  void g() {\n    if (x) {\n      y();\n    }\n    z"), "void g() {");
    // Typing inside the block does not change it; moving to another function does.
    EXPECT_EQ(fim_anchor("void f() {\n    a();\n    b"), fim_anchor("void f() {\n    a();\n    bcd = 3;\n    e"));
    EXPECT_NE(fim_anchor("void f() {\n    a"), fim_anchor("void f() {\n}\nvoid g() {\n    a"));
    EXPECT_EQ(fim_query("a\nb\nc\nd", "x\ny\nz", 2, 1), "c\nd\nx\n");
}

struct RetrieverFixture : ::testing::Test {
    TempDir dir;
    Config cfg;
    opca::metrics::Registry reg;
    std::unique_ptr<Embedder> e = make_lexical_embedder(256);
    std::unique_ptr<Tokenizer> tok = make_tokenizer({});
    std::unique_ptr<Store> store;
    std::unique_ptr<Retriever> r;

    void SetUp() override {
        RepoConfig a;
        a.name = "core";
        a.path = "/x";
        RepoConfig b;
        b.name = "private";
        b.path = "/y";
        cfg.repos = {a, b};
        cfg.access["contractor"] = {"core"};
        cfg.retrieval.min_score = 0.05;
        store = std::make_unique<Store>(dir.path(), "lexical-v2", 256);
        store->replace_file("core", "net/http.cpp", "b1",
                            {chunk_of(*e, "net/http.cpp", "bool parse_header(const std::string& line, std::string& name)", 10)});
        store->replace_file("core", "net/socket.cpp", "b2",
                            {chunk_of(*e, "net/socket.cpp", "int open_socket(const char* host, int port)", 3)});
        store->replace_file("private", "billing/invoice.cpp", "b3",
                            {chunk_of(*e, "billing/invoice.cpp", "double invoice_total(header line items)", 1)});
        r = std::make_unique<Retriever>(cfg, *store, *e, *tok, reg);
        r->start();
    }
    json infill(const std::string& prefix) {
        return json{{"input_prefix", prefix}, {"input_suffix", "\n}\n"}, {"filename", "src/main.cpp"}};
    }
    // Repeats the request until the background refresh has produced a set (first call is stale).
    Retriever::Result settle(const json& body, const std::string& user, const std::string& endpoint = "infill") {
        Retriever::Result res;
        for (int i = 0; i < 200; ++i) {
            res = r->augment(endpoint, body, user, false);
            if (res.changed) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        return res;
    }
};

TEST_F(RetrieverFixture, InfillGetsSnippetsWithoutWaiting) {
    const auto body = infill("void handle(conn c) {\n    // parse the header line\n    parse_");
    const auto first = r->augment("infill", body, "alice", false);
    EXPECT_FALSE(first.changed) << "the first request must not wait for retrieval";
    const auto res = settle(body, "alice");
    ASSERT_TRUE(res.changed);
    ASSERT_TRUE(res.body["input_extra"].is_array());
    EXPECT_EQ(res.body["input_extra"][0]["filename"], "core/net/http.cpp");
    EXPECT_GT(res.chunks, 0);
    EXPECT_LE(res.tokens, cfg.budgets.fim_tokens);
    // Same block, more typing: same snippet set (stable prompt prefix).
    const auto again = r->augment("infill", infill("void handle(conn c) {\n    // parse the header line\n    parse_header(l"), "alice", false);
    EXPECT_EQ(again.body["input_extra"], res.body["input_extra"]);
}

TEST_F(RetrieverFixture, AccessListsLimitRetrieval) {
    const auto body = infill("double total() {\n    // invoice total of header line items\n    ");
    const auto res = settle(body, "contractor");
    if (res.changed) {
        for (const auto& c : res.body["input_extra"]) EXPECT_EQ(c["filename"].get<std::string>().rfind("core/", 0), 0u);
    }
    for (const auto& h : r->search("invoice total header line items", "contractor", 10)) EXPECT_EQ(h.chunk.repo, "core");
    bool private_seen = false;
    for (const auto& h : r->search("invoice total header line items", "alice", 10)) private_seen |= h.chunk.repo == "private";
    EXPECT_TRUE(private_seen);
}

TEST_F(RetrieverFixture, IdeChunksKeptLastAndBudgetRespected) {
    json body = infill("void handle() {\n    // parse header line\n    ");
    body["input_extra"] = json::array({{{"filename", "src/open_tab.cpp"}, {"text", "int open_tab_helper();"}}});
    const auto res = settle(body, "bob");
    ASSERT_TRUE(res.changed);
    const auto& extra = res.body["input_extra"];
    EXPECT_EQ(extra.back()["filename"], "src/open_tab.cpp");  // the IDE's own chunk stays most relevant
    cfg.budgets.fim_total_extra_tokens = 5;  // no room left after the IDE's chunk
    EXPECT_FALSE(r->augment("infill", body, "bob", false).changed);
}

TEST_F(RetrieverFixture, CodeAlreadyInThePromptIsNotRepeated) {
    const std::string prefix = "bool parse_header(const std::string& line, std::string& name)\n{\n    // parse header line\n    ";
    const auto res = settle(infill(prefix), "carol");
    if (res.changed) {
        for (const auto& c : res.body["input_extra"]) EXPECT_NE(c["filename"], "core/net/http.cpp");
    }
}

TEST_F(RetrieverFixture, ChatContextOnlyWhenAsked) {
    json chat = {{"messages", {{{"role", "system"}, {"content", "You are helpful."}}, {{"role", "user"}, {"content", "How do we parse a header line?"}}}}};
    const auto plain = r->augment("chat", chat, "alice", false);
    EXPECT_FALSE(plain.changed);
    chat["opca_context"] = true;
    const auto res = r->augment("chat", chat, "alice", false);
    ASSERT_TRUE(res.changed);
    EXPECT_FALSE(res.body.contains("opca_context"));
    const std::string sys = res.body["messages"][0]["content"];
    EXPECT_EQ(sys.rfind("You are helpful.", 0), 0u);
    EXPECT_NE(sys.find("core/net/http.cpp"), std::string::npos);
    EXPECT_NE(sys.find("```cpp"), std::string::npos);
    // Header form, no system message yet: one is inserted.
    json bare = {{"messages", {{{"role", "user"}, {"content", "open a socket to a host and port"}}}}};
    const auto viah = r->augment("chat", bare, "alice", true);
    ASSERT_TRUE(viah.changed);
    EXPECT_EQ(viah.body["messages"][0]["role"], "system");
    EXPECT_EQ(viah.body["messages"].size(), 2u);
}

TEST_F(RetrieverFixture, PlainCompletionsAreLeftAlone) {
    EXPECT_FALSE(r->augment("completions", json{{"prompt", "def f("}}, "alice", false).changed);
    EXPECT_FALSE(r->augment("completion", json{{"prompt", "def f("}}, "alice", false).changed);
    EXPECT_FALSE(r->augment("infill", json::array(), "alice", false).changed);
}

TEST_F(RetrieverFixture, ClientTemplatedFimPromptsGetSnippets) {
    // Continue's llama.cpp provider: POST /completion with the Qwen FIM template filled in by the client.
    const std::string prompt =
        "<|file_sep|>src/main.cpp\n<|fim_prefix|>void handle(conn c) {\n    // parse the header line\n    "
        "<|fim_suffix|>\n}\n<|fim_middle|>";
    const auto res = settle(json{{"prompt", prompt}, {"stream", true}, {"n_predict", 64}}, "alice", "completion");
    ASSERT_TRUE(res.changed);
    ASSERT_TRUE(res.body.contains("input_extra"));
    EXPECT_EQ(res.body["input_extra"][0]["filename"], "core/net/http.cpp");
    EXPECT_EQ(res.body["prompt"], prompt);  // the prompt itself is untouched; opca-inferd merges the chunks
    // The OpenAI route takes the same template.
    EXPECT_TRUE(settle(json{{"prompt", prompt}}, "alice", "completions").changed);
}

}  // namespace
