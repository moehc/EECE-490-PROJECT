// Context engine end to end: git and directory sources, incremental indexing, secret redaction,
// per-user access, the HTTP API, the real embedding service, and the gateway asking the engine for
// context.

#include "opca/common/keys.hpp"
#include "opca/context/chunker.hpp"
#include "opca/context/embedder.hpp"
#include "opca/context/indexer.hpp"
#include "opca/context/retriever.hpp"
#include "opca/context/server.hpp"
#include "opca/context/sources.hpp"
#include "opca/context/store.hpp"
#include "opca/gateway/gateway.hpp"
#include "opca/inferd/engine.hpp"
#include "opca/inferd/server.hpp"
#include "test_env.hpp"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <gtest/gtest.h>

#include <filesystem>
#include <thread>

namespace {

using namespace opca;
using namespace opca::context;
using json = nlohmann::json;
using namespace std::chrono_literals;
using opca::testing::TempDir;
using opca::testing::write_file;

namespace fs = std::filesystem;

// A git working repository driven with the git CLI.
struct GitRepo {
    std::string dir;
    explicit GitRepo(std::string d) : dir(std::move(d)) {
        fs::create_directories(dir);
        git({"init", "-q", "-b", "main"});
    }
    std::string git(std::vector<std::string> args) const {
        std::vector<std::string> argv = {find_program("git"), "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-C", dir};
        argv.insert(argv.end(), args.begin(), args.end());
        return run_program(argv);
    }
    void put(const std::string& path, const std::string& text) const {
        fs::create_directories(fs::path(dir + "/" + path).parent_path());
        write_file(dir + "/" + path, text);
    }
    void commit(const std::string& msg) const {
        git({"add", "-A"});
        git({"commit", "-q", "-m", msg});
    }
};

const char* kHttp = R"(#include <string>

// Splits "Name: value" into its two halves.
bool parse_header(const std::string& line, std::string& name, std::string& value) {
    const auto colon = line.find(':');
    if (colon == std::string::npos) return false;
    name = line.substr(0, colon);
    value = line.substr(colon + 1);
    return true;
}
)";

const char* kSocket = R"(#include <string>

int open_socket(const std::string& host, int port) {
    // resolve the host, connect a TCP socket to the port, return the descriptor
    return connect_tcp(resolve(host), port);
}
)";

const char* kSecrets = R"(#pragma once
// Deployment settings.
const char* kDatabasePassword = "Pr0d-Db-Passw0rd!";
const char* kAwsKeyId = "AKIAIOSFODNN7EXAMPLE";
int retry_count = 3;
)";

struct ContextEngine {
    TempDir dir;
    Config cfg;
    metrics::Registry reg;
    std::unique_ptr<Tokenizer> tok = make_tokenizer({});
    std::unique_ptr<Embedder> embedder;
    std::unique_ptr<Chunker> chunker;
    std::unique_ptr<Store> store;
    std::unique_ptr<Indexer> indexer;
    std::unique_ptr<Retriever> retriever;

    explicit ContextEngine(std::vector<RepoConfig> repos, std::unique_ptr<Embedder> e = make_lexical_embedder(512)) : embedder(std::move(e)) {
        cfg.repos = std::move(repos);
        cfg.index.extensions = default_extensions();
        cfg.index.exclude_dirs = default_exclude_dirs();
        cfg.chunking.min_chunk_tokens = 4;
        cfg.retrieval.min_score = 0.05;
        chunker = std::make_unique<Chunker>(cfg.chunking, *tok);
        store = std::make_unique<Store>(dir.path(), embedder->signature(), embedder->dims());
        indexer = std::make_unique<Indexer>(cfg, *store, *chunker, *embedder, reg);
        retriever = std::make_unique<Retriever>(cfg, *store, *embedder, *tok, reg);
    }
    RepoStatus status(size_t i = 0) const { return indexer->status().at(i); }
};

RepoConfig repo(const std::string& name, const std::string& path, const std::string& kind = "git") {
    RepoConfig r;
    r.name = name;
    r.path = path;
    r.kind = kind;
    r.ref = kind == "git" ? "refs/heads/main" : "HEAD";
    return r;
}

// ---- sources ----

TEST(ContextSources, GitPlumbingOnACloneAndABareMirror) {
    TempDir dir;
    GitRepo g(dir.file("work"));
    g.put("src/http.cpp", kHttp);
    g.put("docs/readme.md", "# hi\n");
    g.commit("one");
    GitSource src(g.dir, "refs/heads/main");
    const auto rev = src.revision();
    ASSERT_EQ(rev.size(), 40u);
    const auto files = src.list(rev);
    ASSERT_EQ(files.size(), 2u);
    EXPECT_EQ(files[1].path, "src/http.cpp");
    EXPECT_EQ(files[1].size, std::string(kHttp).size());
    EXPECT_EQ(src.read({files[1]}).at(0), kHttp);

    // The deployment indexes bare mirrors (git fetch on the host).
    run_program({find_program("git"), "clone", "-q", "--mirror", g.dir, dir.file("mirror.git")});
    GitSource mirror(dir.file("mirror.git"), "refs/heads/main");
    EXPECT_EQ(mirror.revision(), rev);
    EXPECT_EQ(GitSource(dir.file("mirror.git"), "refs/heads/nope").revision(), "");
    EXPECT_THROW(GitSource(g.dir, "HEAD", "/nonexistent/git"), std::runtime_error);
}

TEST(ContextSources, DirectoriesSkipExcludedTreesAndSymlinks) {
    TempDir dir;
    write_file(dir.file("a.cpp"), "int a;");
    fs::create_directories(dir.file("node_modules/x"));
    write_file(dir.file("node_modules/x/b.js"), "var b;");
    fs::create_symlink("/etc/passwd", dir.file("link.cpp"));
    DirSource src(dir.path(), default_exclude_dirs());
    const auto files = src.list({});
    ASSERT_EQ(files.size(), 1u);
    EXPECT_EQ(files[0].path, "a.cpp");
    const auto r1 = src.revision();
    std::this_thread::sleep_for(20ms);
    write_file(dir.file("a.cpp"), "int a = 2;");
    EXPECT_NE(src.revision(), r1);
}

TEST(ContextSources, RunProgramReportsFailuresAndHandlesLargeIo) {
    EXPECT_THROW(run_program({find_program("false")}), std::runtime_error);
    std::string big(3u << 20, 'x');
    EXPECT_EQ(run_program({find_program("cat")}, big).size(), big.size());  // stdin and stdout both larger than a pipe
}

// ---- indexing ----

TEST(ContextIndexer, IncrementalByBlobWithVectorCache) {
    TempDir dir;
    GitRepo g(dir.file("core"));
    g.put("net/http.cpp", kHttp);
    g.put("net/socket.cpp", kSocket);
    g.put("third_party/lib/x.cpp", "int vendored_code_should_not_be_indexed();\n");
    g.put("README.md", "docs\n");
    g.commit("init");
    ContextEngine e({repo("core", g.dir)});
    e.indexer->run_once();
    auto s = e.status();
    ASSERT_EQ(s.state, "ready") << s.error;
    EXPECT_EQ(s.files_changed, 2u);
    EXPECT_GT(s.chunks_embedded, 0u);
    EXPECT_EQ(e.store->stats().files, 2u);
    auto hits = e.retriever->search("parse a header line into name and value", "alice", 3);
    ASSERT_FALSE(hits.empty());
    EXPECT_EQ(hits[0].chunk.path, "net/http.cpp");
    EXPECT_EQ(hits[0].chunk.start_line, 1);  // a small file is one chunk
    EXPECT_NE(hits[0].chunk.text.find("// Splits \"Name: value\""), std::string::npos);

    // Nothing changed: nothing is read.
    e.indexer->run_once();
    EXPECT_EQ(e.status().files_changed, 2u) << "a pass without a new commit leaves the last pass's numbers";

    // One file changes, one is added, one is deleted.
    g.put("net/socket.cpp", std::string(kSocket) + "\nint close_socket(int fd) { return close(fd); }\n");
    g.put("net/tls.cpp", "int tls_handshake(int fd) {\n    // negotiate TLS 1.3 on the socket\n    return do_handshake(fd);\n}\n");
    g.git({"rm", "-q", "net/http.cpp"});
    g.commit("change");
    e.indexer->run_once();
    s = e.status();
    ASSERT_EQ(s.state, "ready") << s.error;
    EXPECT_EQ(s.files_changed, 2u);
    EXPECT_EQ(s.files_removed, 1u);
    EXPECT_EQ(e.store->stats().files, 2u);
    for (const auto& h : e.retriever->search("parse header line name value", "alice", 10)) EXPECT_NE(h.chunk.path, "net/http.cpp");

    // Reverting brings the old file back from the vector cache without new embeddings... unless
    // compaction dropped the unused vector; either way the result is the same index.
    g.put("net/http.cpp", kHttp);
    g.commit("revert");
    e.indexer->run_once();
    EXPECT_EQ(e.status().files_changed, 1u);
    EXPECT_EQ(e.retriever->search("parse a header line into name and value", "alice", 1).at(0).chunk.path, "net/http.cpp");
}

TEST(ContextIndexer, SecretsNeverReachTheIndex) {
    TempDir dir;
    GitRepo g(dir.file("core"));
    g.put("config/settings.hpp", kSecrets);
    g.commit("init");
    ContextEngine e({repo("core", g.dir)});
    e.indexer->run_once();
    ASSERT_EQ(e.status().state, "ready") << e.status().error;
    EXPECT_EQ(e.status().secrets_redacted, 2u);
    const auto hits = e.retriever->search("database password aws key deployment settings", "alice", 10);
    ASSERT_FALSE(hits.empty());
    for (const auto& h : hits) {
        EXPECT_EQ(h.chunk.text.find("Pr0d-Db-Passw0rd!"), std::string::npos);
        EXPECT_EQ(h.chunk.text.find("AKIAIOSFODNN7EXAMPLE"), std::string::npos);
    }
    EXPECT_NE(hits[0].chunk.text.find("<redacted:assignment>"), std::string::npos);
    // The on-disk files do not hold it either.
    for (const auto& f : fs::recursive_directory_iterator(e.dir.path())) {
        if (!f.is_regular_file()) continue;
        EXPECT_EQ(opca::testing::read_file(f.path().string()).find("Pr0d-Db-Passw0rd!"), std::string::npos) << f.path();
    }
}

TEST(ContextIndexer, AccessListsAndRemovedRepos) {
    TempDir dir;
    GitRepo a(dir.file("core"));
    a.put("net/http.cpp", kHttp);
    a.commit("a");
    GitRepo b(dir.file("payroll"));
    b.put("pay/salary.cpp", "double monthly_salary(double annual) {\n    // twelve payments a year\n    return annual / 12;\n}\n");
    b.commit("b");
    {
        ContextEngine e({repo("core", a.dir), repo("payroll", b.dir)});
        e.cfg.access["contractor"] = {"core"};
        e.indexer->run_once();
        bool payroll_seen = false;
        for (const auto& h : e.retriever->search("monthly salary annual payments", "alice", 10)) payroll_seen |= h.chunk.repo == "payroll";
        EXPECT_TRUE(payroll_seen);
        for (const auto& h : e.retriever->search("monthly salary annual payments", "contractor", 10)) EXPECT_EQ(h.chunk.repo, "core");
        EXPECT_TRUE(e.retriever->search("monthly salary", "alice", 10, {"payroll"}).size() >= 1);
        EXPECT_TRUE(e.retriever->search("monthly salary", "contractor", 10, {"payroll"}).empty());  // cannot widen by asking
        e.store->save();
        // Same index directory, payroll no longer configured: it is removed.
        Config cfg2 = e.cfg;
        cfg2.repos.pop_back();
        Indexer again(cfg2, *e.store, *e.chunker, *e.embedder, e.reg);
        EXPECT_EQ(e.store->repos(), std::vector<std::string>{"core"});
        EXPECT_EQ(e.store->stats().files, 1u);
    }
}

TEST(ContextIndexer, DirectorySourcesAndFailedPassesResume) {
    TempDir dir;
    fs::create_directories(dir.file("tree/src"));
    write_file(dir.file("tree/src/a.py"), "def area(radius):\n    # circle area from the radius\n    return 3.14159 * radius * radius\n");
    write_file(dir.file("tree/src/blob.bin.cpp"), std::string("\0\0\0binary", 9));

    // An embedder that fails once, like an embedding service that is still loading.
    struct Flaky : Embedder {
        std::unique_ptr<Embedder> inner = make_lexical_embedder(256);
        int failures = 1;
        std::vector<std::vector<float>> embed(const std::vector<std::string>& t, bool q) override {
            if (!q && failures-- > 0) throw std::runtime_error("embedding service unreachable");
            return inner->embed(t, q);
        }
        std::string signature() override { return inner->signature(); }
        int dims() override { return inner->dims(); }
    };
    ContextEngine e({repo("tree", dir.file("tree"), "dir")}, std::make_unique<Flaky>());
    e.indexer->run_once();
    EXPECT_EQ(e.status().state, "error");
    EXPECT_NE(e.status().error.find("unreachable"), std::string::npos);
    EXPECT_EQ(e.store->repo_commit("tree"), "");
    e.indexer->run_once();
    ASSERT_EQ(e.status().state, "ready") << e.status().error;
    EXPECT_EQ(e.store->stats().files, 2u);   // the binary file is recorded, with no chunks
    EXPECT_EQ(e.store->stats().chunks, 1u);
    EXPECT_EQ(e.retriever->search("circle area radius", "alice", 1).at(0).chunk.path, "src/a.py");
}

// ---- the real embedding service ----

struct InferdProcess {
    std::string key = generate_key();
    inferd::Config cfg = inferd::parse_config(opca::testing::tiny_config_toml({}));
    metrics::Registry reg;
    inferd::Engine engine{cfg, reg};
    std::unique_ptr<inferd::Server> server;
    std::thread thread;
    int port = 0;
    InferdProcess() {
        engine.load();
        engine.start();
        server = std::make_unique<inferd::Server>(cfg, engine, reg, KeyStore::parse(key_file_line(key, "context", true) + "\n"));
        port = server->bind();
        thread = std::thread([this] { server->serve(); });
    }
    ~InferdProcess() {
        server->stop();
        thread.join();
        engine.stop();
    }
};

TEST(ContextService, IndexesWithTheInferenceServiceEmbeddings) {
    InferdProcess inferd;
    TempDir dir;
    write_file(dir.file("key"), inferd.key + "\n");
    Config cfg;
    cfg.embeddings.url = "http://127.0.0.1:" + std::to_string(inferd.port);
    cfg.embeddings.api_key_file = dir.file("key");
    cfg.embeddings.query_instruction = "";  // the random tiny model: exact text must map to the same vector
    auto emb = make_embedder(cfg);
    EXPECT_EQ(emb->signature(), "service:tiny-embed");
    EXPECT_GT(emb->dims(), 0);
    GitRepo g(dir.file("core"));
    g.put("net/http.cpp", kHttp);
    g.put("net/socket.cpp", kSocket);
    g.commit("init");
    ContextEngine e({repo("core", g.dir)}, std::move(emb));
    e.indexer->run_once();
    ASSERT_EQ(e.status().state, "ready") << e.status().error;
    // The random-weight model has no semantics, but identical input gives an identical vector.
    std::string socket_text = kSocket;
    socket_text.pop_back();  // chunk text has no trailing newline
    const auto hits = e.store->search(e.embedder->embed({"net/socket.cpp\n" + socket_text}, false).at(0), 1, {"core"});
    ASSERT_EQ(hits.size(), 1u);
    EXPECT_EQ(hits[0].chunk.path, "net/socket.cpp");
    EXPECT_GT(hits[0].score, 0.999f);
}

// ---- HTTP API and the gateway ----

struct ContextServer {
    ContextEngine e;
    std::string gateway_key = generate_key();
    std::string admin_key = generate_key();
    std::unique_ptr<Server> server;
    std::thread thread;
    int port = 0;
    explicit ContextServer(std::vector<RepoConfig> repos) : e(std::move(repos)) {
        e.cfg.server.port = 0;
        e.indexer->run_once();
        e.retriever->start();
        server = std::make_unique<Server>(e.cfg, *e.retriever, *e.indexer, *e.store, e.reg,
                                          KeyStore::parse(key_file_line(gateway_key, "gateway", true) + "\n" +
                                                          key_file_line(admin_key, "admin", false) + "\n"));
        port = server->bind();
        thread = std::thread([this] { server->serve(); });
        std::this_thread::sleep_for(20ms);
    }
    ~ContextServer() {
        server->stop();
        thread.join();
        e.retriever->stop();
    }
    httplib::Result post(const std::string& path, const json& body, httplib::Headers h) const {
        httplib::Client c("127.0.0.1", port);
        return c.Post(path, h, body.dump(), "application/json");
    }
};

TEST(ContextHttp, AugmentSearchContinueAndStatus) {
    TempDir dir;
    GitRepo g(dir.file("core"));
    g.put("net/http.cpp", kHttp);
    g.put("net/socket.cpp", kSocket);
    g.commit("init");
    ContextServer cs({repo("core", g.dir)});
    const httplib::Headers as_gateway = {{"Authorization", "Bearer " + cs.gateway_key}, {"X-OPCA-Scope", "alice"},
                                         {"X-OPCA-Endpoint", "infill"}};
    const json infill = {{"input_prefix", "void client() {\n    // split the header line into name and value\n    "},
                         {"input_suffix", "}\n"}};
    auto first = cs.post("/v1/context/augment", infill, as_gateway);
    ASSERT_TRUE(first);
    EXPECT_EQ(first->status, 204);  // nothing cached yet; the refresh runs in the background
    httplib::Result r;
    for (int i = 0; i < 100; ++i) {
        r = cs.post("/v1/context/augment", infill, as_gateway);
        if (r && r->status == 200) break;
        std::this_thread::sleep_for(10ms);
    }
    ASSERT_TRUE(r);
    ASSERT_EQ(r->status, 200);
    const auto body = json::parse(r->body);
    EXPECT_EQ(body["input_extra"][0]["filename"], "core/net/http.cpp");
    EXPECT_GT(std::stoi(r->get_header_value("X-OPCA-Context-Chunks")), 0);

    // Scope forwarding needs the forward-scope key.
    auto forged = cs.post("/v1/context/augment", infill,
                          {{"Authorization", "Bearer " + cs.admin_key}, {"X-OPCA-Scope", "alice"}, {"X-OPCA-Endpoint", "infill"}});
    EXPECT_EQ(forged->status, 403);
    EXPECT_EQ(cs.post("/v1/context/augment", infill, {{"X-OPCA-Endpoint", "infill"}})->status, 401);
    auto bad = cs.post("/v1/context/augment", infill, {{"Authorization", "Bearer " + cs.gateway_key}, {"X-OPCA-Endpoint", "nope"}});
    EXPECT_EQ(bad->status, 400);

    auto search = cs.post("/v1/context/search", {{"query", "open a tcp socket to host and port"}, {"top_k", 2}},
                          {{"Authorization", "Bearer " + cs.admin_key}});
    ASSERT_EQ(search->status, 200);
    EXPECT_EQ(json::parse(search->body)["data"][0]["path"], "net/socket.cpp");

    auto cont = cs.post("/v1/context/continue", {{"query", "open a tcp socket"}, {"fullInput", "@repo open a tcp socket"}},
                        {{"Authorization", "Bearer " + cs.admin_key}});
    ASSERT_EQ(cont->status, 200);
    const auto items = json::parse(cont->body);
    ASSERT_TRUE(items.is_array());
    ASSERT_FALSE(items.empty());
    EXPECT_NE(items[0]["content"].get<std::string>().find("open_socket"), std::string::npos);
    EXPECT_TRUE(items[0].contains("name") && items[0].contains("description"));

    httplib::Client c("127.0.0.1", cs.port);
    auto st = c.Get("/v1/context/status", httplib::Headers{{"Authorization", "Bearer " + cs.admin_key}});
    ASSERT_EQ(st->status, 200);
    const auto status = json::parse(st->body);
    EXPECT_EQ(status["repos"][0]["state"], "ready");
    EXPECT_EQ(status["index"]["files"], 2);
    EXPECT_EQ(c.Get("/health")->status, 200);
    EXPECT_NE(c.Get("/metrics")->body.find("opca_context_chunks"), std::string::npos);
}

// A minimal inference backend that records the last request body.
struct RecordingBackend {
    httplib::Server srv;
    std::thread thread;
    int port = 0;
    std::mutex m;
    std::string last_body;
    RecordingBackend() {
        srv.Get("/health", [](const httplib::Request&, httplib::Response& res) { res.set_content(R"({"status":"ok"})", "application/json"); });
        const auto record = [this](const httplib::Request& req, httplib::Response& res) {
            {
                std::lock_guard lock(m);
                last_body = req.body;
            }
            res.set_content(R"({"content":"x","tokens_predicted":1,"tokens_evaluated":5})", "application/json");
        };
        srv.Post("/infill", record);
        srv.Post("/completion", record);
        port = srv.bind_to_any_port("127.0.0.1");
        thread = std::thread([this] { srv.listen_after_bind(); });
        std::this_thread::sleep_for(20ms);
    }
    ~RecordingBackend() {
        srv.stop();
        thread.join();
    }
    json body() {
        std::lock_guard lock(m);
        return last_body.empty() ? json() : json::parse(last_body);
    }
};

TEST(ContextGateway, InlineCompletionGetsRepositoryContextThroughTheGateway) {
    TempDir dir;
    GitRepo g(dir.file("core"));
    g.put("net/http.cpp", kHttp);
    g.commit("init");
    auto cs = std::make_unique<ContextServer>(std::vector<RepoConfig>{repo("core", g.dir)});
    RecordingBackend be;
    const std::string user_key = generate_key();
    write_file(dir.file("users.keys"), key_file_line(user_key, "alice", false) + "\n");
    write_file(dir.file("ctx.key"), cs->gateway_key + "\n");
    std::ostringstream t;
    t << "[server]\nhost = \"127.0.0.1\"\nport = 0\nallow_plaintext = true\n[server.tls]\nenabled = false\n"
      << "[auth]\nkey_file = \"users.keys\"\n[audit]\npath = \"audit.jsonl\"\n[health]\ninterval_ms = 100\n"
      << "[context]\ncompletion_timeout_ms = 200\n"
      << "[[backends]]\nname = \"gpu\"\nurl = \"http://127.0.0.1:" << be.port << "\"\nroles = [\"completion\"]\n"
      << "[[backends]]\nname = \"ctx\"\nurl = \"http://127.0.0.1:" << cs->port << "\"\nroles = [\"context\"]\napi_key_file = \"ctx.key\"\n";
    const auto gcfg = gateway::parse_config(t.str(), dir.path());
    metrics::Registry reg;
    gateway::AuditLog audit(gcfg.audit.path, gcfg.audit.max_bytes, false);
    gateway::Router router(gcfg, reg);
    router.check_now();
    gateway::Gateway gw(gcfg, reg, KeyStore::parse(key_file_line(user_key, "alice", false) + "\n"), audit, router);
    const int port = gw.bind();
    std::thread th([&] { gw.serve(); });
    std::this_thread::sleep_for(20ms);

    httplib::Client c("127.0.0.1", port);
    c.set_bearer_token_auth(user_key);
    const json req = {{"input_prefix", "void client() {\n    // split the header line into name and value\n    "}, {"input_suffix", "}\n"}};
    bool got_context = false;
    for (int i = 0; i < 100 && !got_context; ++i) {
        auto r = c.Post("/infill", req.dump(), "application/json");
        ASSERT_TRUE(r);
        ASSERT_EQ(r->status, 200);
        const auto b = be.body();
        got_context = b.contains("input_extra") && b["input_extra"][0]["filename"] == "core/net/http.cpp";
        if (!got_context) std::this_thread::sleep_for(10ms);
    }
    EXPECT_TRUE(got_context);
    // Continue's llama.cpp provider: a client-templated FIM prompt on /completion gets the same context.
    const json cont = {{"prompt", "<|fim_prefix|>void client() {\n    // split the header line into name and value\n    "
                                  "<|fim_suffix|>}\n<|fim_middle|>"},
                       {"stream", false}, {"n_predict", 32}};
    got_context = false;
    for (int i = 0; i < 100 && !got_context; ++i) {
        auto r = c.Post("/completion", cont.dump(), "application/json");
        ASSERT_TRUE(r);
        ASSERT_EQ(r->status, 200);
        const auto b = be.body();
        got_context = b.contains("input_extra") && b["input_extra"][0]["filename"] == "core/net/http.cpp" && b["prompt"] == cont["prompt"];
        if (!got_context) std::this_thread::sleep_for(10ms);
    }
    EXPECT_TRUE(got_context);
    // Search through the gateway (role context).
    auto s = c.Post("/v1/context/search", json({{"query", "header line"}}).dump(), "application/json");
    ASSERT_TRUE(s);
    EXPECT_EQ(s->status, 200);

    // The context engine goes away: completions still work, without context.
    cs.reset();
    auto r = c.Post("/infill", req.dump(), "application/json");
    ASSERT_TRUE(r);
    EXPECT_EQ(r->status, 200);
    EXPECT_FALSE(be.body().contains("input_extra"));
    EXPECT_NE(reg.render().find("opca_gateway_context_skipped_total"), std::string::npos);
    gw.stop();
    th.join();
}

}  // namespace
