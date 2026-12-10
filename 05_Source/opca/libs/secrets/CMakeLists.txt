add_library(opca_secrets STATIC src/secrets.cpp)
target_include_directories(opca_secrets PUBLIC include)
opca_target_defaults(opca_secrets)
