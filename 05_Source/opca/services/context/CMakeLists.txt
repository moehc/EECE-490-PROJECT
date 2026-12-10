add_library(opca_context_core STATIC
    src/chunker.cpp
    src/config.cpp
    src/embedder.cpp
    src/indexer.cpp
    src/retriever.cpp
    src/server.cpp
    src/sources.cpp
    src/store.cpp
)
target_include_directories(opca_context_core PUBLIC include)
target_link_libraries(opca_context_core
    PUBLIC opca_common opca_json opca_secrets
    PRIVATE opca_toml opca_httplib opca_llama opca_ts_grammars opca_hnswlib SQLite::SQLite3)
opca_target_defaults(opca_context_core)

add_executable(opca-contextd src/main.cpp)
target_link_libraries(opca-contextd PRIVATE opca_context_core Threads::Threads)
opca_target_defaults(opca-contextd)

install(TARGETS opca-contextd RUNTIME DESTINATION bin)
