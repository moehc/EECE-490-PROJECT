include(GoogleTest)

add_library(opca_test_support STATIC
    support/test_env.cpp
    support/tiny_model.cpp
    support/tls_certs.cpp
)
target_include_directories(opca_test_support PUBLIC support)
target_link_libraries(opca_test_support PUBLIC opca_llama opca_pki OpenSSL::Crypto)
opca_target_defaults(opca_test_support)

add_executable(opca_unit_tests
    unit/test_audit.cpp
    unit/test_auth.cpp
    unit/test_bench.cpp
    unit/test_common.cpp
    unit/test_config.cpp
    unit/test_context.cpp
    unit/test_fim.cpp
    unit/test_gateway_config.cpp
    unit/test_limiter.cpp
    unit/test_pki.cpp
    unit/test_prefix_cache.cpp
    unit/test_process.cpp
    unit/test_review.cpp
    unit/test_secrets.cpp
    unit/test_security.cpp
    unit/test_step_cost.cpp
    unit/test_stop.cpp
)
target_link_libraries(opca_unit_tests PRIVATE
    opca_inferd_core opca_gateway_core opca_context_core opca_review_core opca_bench_core opca_pki opca_secrets opca_test_support OpenSSL::Crypto GTest::gtest_main)
target_compile_definitions(opca_unit_tests PRIVATE OPCA_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
opca_target_defaults(opca_unit_tests)
gtest_discover_tests(opca_unit_tests DISCOVERY_TIMEOUT 60 PROPERTIES LABELS unit TIMEOUT 120)

add_executable(opca_integration_tests
    integration/test_context.cpp
    integration/test_egress.cpp
    integration/test_engine.cpp
    integration/test_gateway.cpp
    integration/test_review.cpp
    integration/test_server.cpp
)
target_link_libraries(opca_integration_tests PRIVATE
    opca_inferd_core opca_gateway_core opca_context_core opca_review_core opca_test_support opca_httplib GTest::gtest_main)
target_compile_definitions(opca_integration_tests PRIVATE
    OPCA_INFERD_BIN="$<TARGET_FILE:opca-inferd>"
    OPCA_BENCH_BIN="$<TARGET_FILE:opca-bench>"
    OPCA_GATEWAYD_BIN="$<TARGET_FILE:opca-gatewayd>"
    OPCA_KEYS_BIN="$<TARGET_FILE:opca-keys>"
    OPCA_CA_BIN="$<TARGET_FILE:opca-ca>"
    OPCA_CONTEXTD_BIN="$<TARGET_FILE:opca-contextd>"
    OPCA_REVIEWD_BIN="$<TARGET_FILE:opca-reviewd>"
    OPCA_REDACT_BIN="$<TARGET_FILE:opca-redact>"
    OPCA_EXEC_BIN="$<TARGET_FILE:opca-exec>"
    OPCA_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
# Options{.field = ...} leaves the other fields at their defaults on purpose.
set_source_files_properties(integration/test_gateway.cpp unit/test_process.cpp PROPERTIES COMPILE_OPTIONS "-Wno-missing-field-initializers")
add_dependencies(opca_integration_tests opca-inferd opca-bench opca-gatewayd opca-keys opca-ca opca-contextd opca-reviewd
                 opca-redact opca-exec)
opca_target_defaults(opca_integration_tests)
gtest_discover_tests(opca_integration_tests DISCOVERY_TIMEOUT 120 PROPERTIES LABELS integration TIMEOUT 900)

# Smoke-test model generator (deployment checks without real weights).
add_executable(opca-tiny-model tools/tiny_model_main.cpp)
target_link_libraries(opca-tiny-model PRIVATE opca_test_support)
opca_target_defaults(opca-tiny-model)

# The fine-tuning pipeline's own tests (standard library only): the FIM layout against the same
# golden cases as the C++ (tests/fixtures/fim_layout.json), metrics, acceptance rules, data cutting.
find_package(Python3 3.9 COMPONENTS Interpreter)
if (Python3_Interpreter_FOUND)
    add_test(NAME python.finetune
             COMMAND ${Python3_EXECUTABLE} -m unittest discover -s ${PROJECT_SOURCE_DIR}/finetune/tests
                     -t ${PROJECT_SOURCE_DIR}/finetune)
    set_tests_properties(python.finetune PROPERTIES LABELS unit TIMEOUT 120)
    # Deployment invariants (deploy/): hardening, published ports, networks, read-only mounts, addresses,
    # monitoring queries against the metrics the services export. Skips its YAML checks without PyYAML.
    add_test(NAME python.deploy
             COMMAND ${Python3_EXECUTABLE} -m unittest discover -s ${PROJECT_SOURCE_DIR}/tests/python)
    set_tests_properties(python.deploy PROPERTIES LABELS unit TIMEOUT 120)
endif()
