add_library(opca_review_core STATIC
    src/analyzers.cpp
    src/config.cpp
    src/finding.cpp
    src/review.cpp
    src/rules.cpp
    src/server.cpp
    src/triage.cpp
)
target_include_directories(opca_review_core PUBLIC include)
target_link_libraries(opca_review_core
    PUBLIC opca_common opca_json opca_secrets
    PRIVATE opca_toml opca_httplib opca_ts_grammars)
opca_target_defaults(opca_review_core)

add_executable(opca-reviewd src/main.cpp)
target_link_libraries(opca-reviewd PRIVATE opca_review_core Threads::Threads)
opca_target_defaults(opca-reviewd)

install(TARGETS opca-reviewd RUNTIME DESTINATION bin)
