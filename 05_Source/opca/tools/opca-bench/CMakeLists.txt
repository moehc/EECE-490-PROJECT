add_library(opca_bench_core STATIC
    src/client.cpp
    src/corpus.cpp
    src/report.cpp
)
target_include_directories(opca_bench_core PUBLIC include)
target_link_libraries(opca_bench_core PUBLIC opca_common opca_json PRIVATE opca_httplib)
opca_target_defaults(opca_bench_core)

add_executable(opca-bench src/main.cpp)
target_link_libraries(opca-bench PRIVATE opca_bench_core Threads::Threads)
opca_target_defaults(opca-bench)

install(TARGETS opca-bench RUNTIME DESTINATION bin)
