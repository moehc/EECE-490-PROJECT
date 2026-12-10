#include "opca/common/fim_text.hpp"

#include <algorithm>

namespace opca {

namespace {

constexpr std::string_view kPre = "<|fim_prefix|>";
constexpr std::string_view kSuf = "<|fim_suffix|>";
constexpr std::string_view kMid = "<|fim_middle|>";
constexpr std::string_view kRepo = "<|repo_name|>";
constexpr std::string_view kSep = "<|file_sep|>";

size_t count(std::string_view s, std::string_view needle) {
    size_t n = 0;
    for (size_t p = s.find(needle); p != std::string_view::npos; p = s.find(needle, p + needle.size())) ++n;
    return n;
}

}  // namespace

std::optional<FimText> parse_fim_text(std::string_view prompt) {
    // Trailing whitespace after <|fim_middle|> is tolerated; anything else means "not FIM".
    while (!prompt.empty() && (prompt.back() == ' ' || prompt.back() == '\n' || prompt.back() == '\t')) prompt.remove_suffix(1);
    if (prompt.size() < kMid.size() || prompt.substr(prompt.size() - kMid.size()) != kMid) return std::nullopt;
    if (count(prompt, kPre) != 1 || count(prompt, kSuf) != 1 || count(prompt, kMid) != 1) return std::nullopt;
    const size_t pre = prompt.find(kPre);
    const size_t suf = prompt.find(kSuf);
    const size_t mid = prompt.size() - kMid.size();
    if (!(pre < suf && suf < mid)) return std::nullopt;

    FimText t;
    t.prefix = std::string(prompt.substr(pre + kPre.size(), suf - pre - kPre.size()));
    t.suffix = std::string(prompt.substr(suf + kSuf.size(), mid - suf - kSuf.size()));

    // The head: optional repo name, then files separated by <|file_sep|>.
    std::string_view head = prompt.substr(0, pre);
    if (head.substr(0, kRepo.size()) == kRepo) {
        head.remove_prefix(kRepo.size());
        // The name ends at a newline or directly at the first <|file_sep|>.
        const size_t end = std::min(head.find('\n'), head.find(kSep));
        t.repo = std::string(head.substr(0, end));
        if (end == std::string_view::npos) head = std::string_view();
        else head.remove_prefix(head[end] == '\n' ? end + 1 : end);
    }
    std::vector<std::pair<std::string, std::string>> files;
    while (!head.empty()) {
        const size_t s = head.find(kSep);
        if (s == std::string_view::npos) {
            // Text outside the file structure (e.g. comments a client put first): keep it in the prefix.
            t.prefix = std::string(head) + t.prefix;
            break;
        }
        if (s > 0) t.prefix = std::string(head.substr(0, s)) + t.prefix;
        head.remove_prefix(s + kSep.size());
        const size_t nl = head.find('\n');
        std::string name(head.substr(0, nl));
        head = nl == std::string_view::npos ? std::string_view() : head.substr(nl + 1);
        const size_t next = head.find(kSep);
        std::string body(head.substr(0, next));
        head = next == std::string_view::npos ? std::string_view() : head.substr(next);
        files.emplace_back(std::move(name), std::move(body));
    }
    if (!files.empty()) {
        // The last file section holds the current file's name; its text, if any, belongs to the prefix.
        t.filename = files.back().first;
        if (!files.back().second.empty()) t.prefix = files.back().second + t.prefix;
        files.pop_back();
        t.extra = std::move(files);
    }
    return t;
}

}  // namespace opca
