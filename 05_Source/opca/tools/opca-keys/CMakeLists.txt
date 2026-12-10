add_executable(opca-keys main.cpp)
target_link_libraries(opca-keys PRIVATE opca_common)
opca_target_defaults(opca-keys)
install(TARGETS opca-keys RUNTIME DESTINATION bin)
