add_library(opca_inferd_core STATIC
    src/config.cpp
    src/engine.cpp
    src/fim.cpp
    src/model.cpp
    src/prefix_cache.cpp
    src/protocol.cpp
    src/server.cpp
    src/step_cost.cpp
    src/stop.cpp
)
target_include_directories(opca_inferd_core PUBLIC include)
target_link_libraries(opca_inferd_core
    PUBLIC opca_common opca_llama opca_json
    PRIVATE opca_toml opca_httplib)
opca_target_defaults(opca_inferd_core)

add_executable(opca-inferd src/main.cpp)
target_link_libraries(opca-inferd PRIVATE opca_inferd_core OpenSSL::Crypto Threads::Threads)
opca_target_defaults(opca-inferd)

install(TARGETS opca-inferd RUNTIME DESTINATION bin)
