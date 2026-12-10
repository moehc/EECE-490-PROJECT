add_library(opca_pki STATIC src/pki.cpp)
target_include_directories(opca_pki PUBLIC include)
target_link_libraries(opca_pki PRIVATE OpenSSL::Crypto)
opca_target_defaults(opca_pki)
