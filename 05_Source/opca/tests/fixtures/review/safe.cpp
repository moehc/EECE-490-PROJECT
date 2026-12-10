// The same four functions written safely: the review must not report any of them.
#include <sqlite3.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

namespace store {

bool find_user(sqlite3* db, const std::string& name) {
    sqlite3_stmt* stmt = nullptr;
    if (sqlite3_prepare_v2(db, "SELECT id, email FROM users WHERE name = ?", -1, &stmt, nullptr) != SQLITE_OK) return false;
    sqlite3_bind_text(stmt, 1, name.c_str(), -1, SQLITE_TRANSIENT);
    const bool found = sqlite3_step(stmt) == SQLITE_ROW;
    sqlite3_finalize(stmt);
    return found;
}

void greet(const char* client_name) {
    char buffer[32];
    std::snprintf(buffer, sizeof buffer, "%s", client_name);
    char copy[32];
    std::strncpy(copy, client_name, sizeof(copy) - 1);
    copy[sizeof copy - 1] = '\0';
    std::printf("hello %s %s\n", buffer, copy);
}

const char* billing_api_key() { return std::getenv("BILLING_API_KEY"); }

std::string read_upload(const std::string& filename) {
    namespace fs = std::filesystem;
    const fs::path base = fs::weakly_canonical("/var/www/uploads");
    const fs::path path = fs::weakly_canonical(base / filename);
    if (path.string().rfind(base.string() + "/", 0) != 0) return {};
    std::ifstream in(path);
    std::stringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

}  // namespace store
