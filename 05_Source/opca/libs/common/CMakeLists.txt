add_library(opca_common STATIC
    src/fim_text.cpp
    src/keys.cpp
    src/log.cpp
    src/metrics.cpp
    src/process.cpp
    src/sandbox.cpp
    src/sha256.cpp
    src/sse.cpp
    src/stats.cpp
    src/utf8.cpp)
target_include_directories(opca_common PUBLIC include)
target_link_libraries(opca_common PUBLIC Threads::Threads PRIVATE OpenSSL::Crypto)
opca_target_defaults(opca_common)
