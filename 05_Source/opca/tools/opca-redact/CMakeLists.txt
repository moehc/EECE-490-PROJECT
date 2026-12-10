add_executable(opca-redact main.cpp)
target_link_libraries(opca-redact PRIVATE opca_secrets)
opca_target_defaults(opca-redact)
install(TARGETS opca-redact RUNTIME DESTINATION bin)
