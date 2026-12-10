add_executable(opca-ca main.cpp)
target_link_libraries(opca-ca PRIVATE opca_pki opca_common)
opca_target_defaults(opca-ca)
install(TARGETS opca-ca RUNTIME DESTINATION bin)
