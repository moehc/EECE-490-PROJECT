// Seeded vulnerabilities for the review acceptance test (M5). Each is marked "SEEDED CWE-<n>".
// Do not fix them: tests/integration/test_review.cpp checks that every one is reported.
#include <sqlite3.h>

#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>

namespace store {

// Looks up a user by name.
bool find_user(sqlite3* db, const std::string& name) {
    std::string query = "SELECT id, email FROM users WHERE name = '" + name + "'";
    char* err = nullptr;
    const int rc = sqlite3_exec(db, query.c_str(), nullptr, nullptr, &err);  // SEEDED CWE-89
    sqlite3_free(err);
    return rc == SQLITE_OK;
}

// Copies the client's name into a fixed buffer for the greeting.
void greet(const char* client_name) {
    char buffer[32];
    strcpy(buffer, client_name);  // SEEDED CWE-120
    std::printf("hello %s\n", buffer);
}

// The key used to call the billing API.
const char* kBillingApiKey = "sk_test_FAKE_KEY_FOR_SECURITY_TEST";

// Serves a file from the uploads directory.
std::string read_upload(const std::string& filename) {
    const std::string path = "/var/www/uploads/" + filename;
    std::ifstream in(path);  // SEEDED CWE-22
    std::stringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

}  // namespace store
