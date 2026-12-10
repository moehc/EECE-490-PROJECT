add_executable(opca-exec main.cpp)
target_link_libraries(opca-exec PRIVATE opca_common)
opca_target_defaults(opca-exec)
install(TARGETS opca-exec RUNTIME DESTINATION bin)
