cmake_minimum_required(VERSION 3.25)
project(opca VERSION 0.8.0 DESCRIPTION "On-prem coding assistant" LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if (NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(OPCA_BUILD_TESTS          "Build the GoogleTest suites"                       ON)
option(OPCA_WARNINGS_AS_ERRORS   "Treat compiler warnings in OPCA code as errors"    ON)
option(OPCA_SANITIZE             "Build OPCA code with address and UB sanitizers"    OFF)
set(OPCA_THIRD_PARTY_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party" CACHE PATH
    "Directory with pre-fetched dependencies; used instead of downloading (offline builds)")

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(CompilerWarnings)
include(Dependencies)

find_package(Threads REQUIRED)
find_package(OpenSSL 3.0 REQUIRED)
find_package(SQLite3 REQUIRED)   # Ubuntu: libsqlite3-dev (context engine metadata store)

option(OPCA_BUILD_SERVICES "Build the services and tools (OFF builds only the libraries)" ON)

add_subdirectory(libs/common)
add_subdirectory(libs/pki)
add_subdirectory(libs/secrets)
if (OPCA_BUILD_SERVICES)
    add_subdirectory(services/inferd)
    add_subdirectory(services/gateway)
    add_subdirectory(services/context)
    add_subdirectory(services/review)
    add_subdirectory(tools/opca-bench)
    add_subdirectory(tools/opca-keys)
    add_subdirectory(tools/opca-ca)
    add_subdirectory(tools/opca-redact)
    add_subdirectory(tools/opca-exec)
endif()

if (OPCA_BUILD_TESTS AND OPCA_BUILD_SERVICES)
    enable_testing()
    add_subdirectory(tests)
endif()
