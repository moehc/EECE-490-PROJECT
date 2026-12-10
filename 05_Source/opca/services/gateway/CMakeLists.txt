add_library(opca_gateway_core STATIC
    src/audit.cpp
    src/backends.cpp
    src/config.cpp
    src/gateway.cpp
    src/limiter.cpp
    src/proxy.cpp
)
target_include_directories(opca_gateway_core PUBLIC include)
target_link_libraries(opca_gateway_core
    PUBLIC opca_common opca_json
    PRIVATE opca_toml opca_httplib OpenSSL::SSL OpenSSL::Crypto)
opca_target_defaults(opca_gateway_core)

add_executable(opca-gatewayd src/main.cpp)
target_link_libraries(opca-gatewayd PRIVATE opca_gateway_core Threads::Threads)
opca_target_defaults(opca-gatewayd)

install(TARGETS opca-gatewayd RUNTIME DESTINATION bin)
