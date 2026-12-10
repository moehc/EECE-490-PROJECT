# Pinned third-party dependencies.
#
# Every dependency is pinned to a release tag; the commit it resolved to when M2 was built is
# recorded next to it and checked by scripts/vendor_deps.sh. If ${OPCA_THIRD_PARTY_DIR}/<name>
# exists, it is used as-is and nothing is downloaded, which is how air-gapped builds work:
# run scripts/vendor_deps.sh once on a connected machine, copy the tree, build offline.

include(FetchContent)
set(FETCHCONTENT_QUIET ON)

macro(opca_declare name repo tag)
    string(TOUPPER "${name}" _opca_upper)
    if (EXISTS "${OPCA_THIRD_PARTY_DIR}/${name}")
        set(FETCHCONTENT_SOURCE_DIR_${_opca_upper} "${OPCA_THIRD_PARTY_DIR}/${name}")
        message(STATUS "opca: using vendored ${name} from ${OPCA_THIRD_PARTY_DIR}/${name}")
    endif()
    FetchContent_Declare(${name} GIT_REPOSITORY ${repo} GIT_TAG ${tag} GIT_SHALLOW TRUE ${ARGN})
endmacro()

#                 name           repository                                      tag       commit
opca_declare(llama_cpp   https://github.com/ggml-org/llama.cpp.git       v1.1.0)   # 171527522610996f5f0acf12334e185156ca8f44
opca_declare(cpp_httplib https://github.com/yhirose/cpp-httplib.git      v0.67.0  SOURCE_SUBDIR opca-header-only) # 7800c3dc5b33285cbb18baa5998de4ff7ef63515
opca_declare(nlohmann_json https://github.com/nlohmann/json.git            v3.12.0  SOURCE_SUBDIR opca-header-only) # 55f93686c01528224f448c19128836e7df245f72
opca_declare(tomlplusplus https://github.com/marzer/tomlplusplus.git     v3.5.1   SOURCE_SUBDIR opca-header-only) # efd80e03356af65c7d4e61c56ffb326b34f8d0f4
# Context engine (M4): parser runtime, grammars, vector index. Sources only; built below.
opca_declare(tree_sitter   https://github.com/tree-sitter/tree-sitter.git            v0.27.2  SOURCE_SUBDIR opca-sources-only) # 3fb7be49145acfb07e33b61ed5689e2b6771b2e9
opca_declare(ts_c          https://github.com/tree-sitter/tree-sitter-c.git          v0.24.2  SOURCE_SUBDIR opca-sources-only) # b780e47fc780ddc8da13afa35a3f4ed5c157823d
opca_declare(ts_cpp        https://github.com/tree-sitter/tree-sitter-cpp.git        v0.23.4  SOURCE_SUBDIR opca-sources-only) # f41e1a044c8a84ea9fa8577fdd2eab92ec96de02
opca_declare(ts_python     https://github.com/tree-sitter/tree-sitter-python.git     v0.25.0  SOURCE_SUBDIR opca-sources-only) # 293fdc02038ee2bf0e2e206711b69c90ac0d413f
opca_declare(ts_javascript https://github.com/tree-sitter/tree-sitter-javascript.git v0.25.0  SOURCE_SUBDIR opca-sources-only) # 44c892e0be055ac465d5eeddae6d3e194424e7de
opca_declare(ts_typescript https://github.com/tree-sitter/tree-sitter-typescript.git v0.23.2  SOURCE_SUBDIR opca-sources-only) # f975a621f4e7f532fe322e13c4f79495e0a7b2e7
opca_declare(hnswlib       https://github.com/nmslib/hnswlib.git                     v0.9.0   SOURCE_SUBDIR opca-sources-only) # d9b3608c83d83b46c96e25088cb1d729b29dcfe9
if (OPCA_BUILD_TESTS)
    opca_declare(googletest https://github.com/google/googletest.git     v1.18.0)  # 063de7e9578f82b369302001269680b4b1553359
endif()

# llama.cpp: library only. No tools, no server, no common (which carries a model downloader),
# no RPC backend (network code). Backends are chosen by the presets (GGML_CUDA / GGML_VULKAN).
set(BUILD_SHARED_LIBS     OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_COMMON    OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS     OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS     OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES  OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER    OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_APP       OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_UI        OFF CACHE BOOL "" FORCE)
set(LLAMA_OPENSSL         OFF CACHE BOOL "" FORCE)
set(LLAMA_CONNECT         OFF CACHE BOOL "" FORCE)
set(GGML_RPC              OFF CACHE BOOL "" FORCE)

set(_opca_deps llama_cpp cpp_httplib nlohmann_json tomlplusplus
    tree_sitter ts_c ts_cpp ts_python ts_javascript ts_typescript hnswlib)
if (OPCA_BUILD_TESTS)
    set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
    set(BUILD_GMOCK   OFF CACHE BOOL "" FORCE)
    list(APPEND _opca_deps googletest)
endif()
FetchContent_MakeAvailable(${_opca_deps})

# Header-only libraries are wrapped in INTERFACE targets (their own CMake projects are not added).
add_library(opca_httplib INTERFACE)
target_include_directories(opca_httplib SYSTEM INTERFACE "${cpp_httplib_SOURCE_DIR}")
# TCP_NODELAY: without it, Nagle's algorithm holds a small write (request body after its headers,
# first SSE event after the response headers) until the peer's delayed ACK, ~40 ms each way.
target_compile_definitions(opca_httplib INTERFACE
    CPPHTTPLIB_OPENSSL_SUPPORT CPPHTTPLIB_THREAD_POOL_COUNT=16 CPPHTTPLIB_TCP_NODELAY=true)
target_link_libraries(opca_httplib INTERFACE OpenSSL::SSL OpenSSL::Crypto Threads::Threads)

add_library(opca_json INTERFACE)
target_include_directories(opca_json SYSTEM INTERFACE "${nlohmann_json_SOURCE_DIR}/single_include")

add_library(opca_toml INTERFACE)
target_include_directories(opca_toml SYSTEM INTERFACE "${tomlplusplus_SOURCE_DIR}/include")
target_compile_definitions(opca_toml INTERFACE TOML_EXCEPTIONS=1 TOML_HEADER_ONLY=1)

# llama.cpp's public headers are treated as system headers so our -Werror does not apply to them.
get_target_property(_opca_llama_inc llama INTERFACE_INCLUDE_DIRECTORIES)
add_library(opca_llama INTERFACE)
target_link_libraries(opca_llama INTERFACE llama ggml)
target_include_directories(opca_llama SYSTEM INTERFACE ${_opca_llama_inc}
    "${llama_cpp_SOURCE_DIR}/ggml/include" "${llama_cpp_SOURCE_DIR}/include")

# tree-sitter runtime (C, one translation unit) and the grammars the chunker understands.
# Third-party C: built without our warning flags.
add_library(opca_tree_sitter STATIC "${tree_sitter_SOURCE_DIR}/lib/src/lib.c")
target_include_directories(opca_tree_sitter SYSTEM PUBLIC "${tree_sitter_SOURCE_DIR}/lib/include"
    PRIVATE "${tree_sitter_SOURCE_DIR}/lib/src")
target_compile_definitions(opca_tree_sitter PRIVATE _POSIX_C_SOURCE=200112L _DEFAULT_SOURCE)
set_target_properties(opca_tree_sitter PROPERTIES C_STANDARD 11 POSITION_INDEPENDENT_CODE ON)
target_compile_options(opca_tree_sitter PRIVATE -w)

add_library(opca_ts_grammars STATIC
    "${ts_c_SOURCE_DIR}/src/parser.c"
    "${ts_cpp_SOURCE_DIR}/src/parser.c" "${ts_cpp_SOURCE_DIR}/src/scanner.c"
    "${ts_python_SOURCE_DIR}/src/parser.c" "${ts_python_SOURCE_DIR}/src/scanner.c"
    "${ts_javascript_SOURCE_DIR}/src/parser.c" "${ts_javascript_SOURCE_DIR}/src/scanner.c"
    "${ts_typescript_SOURCE_DIR}/typescript/src/parser.c" "${ts_typescript_SOURCE_DIR}/typescript/src/scanner.c")
# Each grammar's sources include "tree_sitter/parser.h" relative to their own src/ directory.
foreach(_g c cpp python javascript)
    set_source_files_properties("${ts_${_g}_SOURCE_DIR}/src/parser.c" "${ts_${_g}_SOURCE_DIR}/src/scanner.c"
        PROPERTIES INCLUDE_DIRECTORIES "${ts_${_g}_SOURCE_DIR}/src")
endforeach()
set_source_files_properties("${ts_typescript_SOURCE_DIR}/typescript/src/parser.c" "${ts_typescript_SOURCE_DIR}/typescript/src/scanner.c"
    PROPERTIES INCLUDE_DIRECTORIES "${ts_typescript_SOURCE_DIR}/typescript/src")
set_target_properties(opca_ts_grammars PROPERTIES C_STANDARD 11 POSITION_INDEPENDENT_CODE ON)
target_compile_options(opca_ts_grammars PRIVATE -w -O2)
target_link_libraries(opca_ts_grammars PUBLIC opca_tree_sitter)

add_library(opca_hnswlib INTERFACE)
target_include_directories(opca_hnswlib SYSTEM INTERFACE "${hnswlib_SOURCE_DIR}")
