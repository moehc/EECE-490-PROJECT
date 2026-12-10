#include "opca/bench/corpus.hpp"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>

namespace opca::bench {
namespace {

const char* const kCpp = R"CPP(#include <algorithm>
#include <condition_variable>
#include <cstddef>
#include <functional>
#include <list>
#include <mutex>
#include <optional>
#include <queue>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace inventory {

struct Item {
    std::string sku;
    std::string name;
    int quantity = 0;
    double unit_price = 0.0;
};

// Least-recently-used cache with a fixed capacity. Not thread-safe; wrap it in a mutex.
template <typename Key, typename Value>
class LruCache {
public:
    explicit LruCache(size_t capacity) : capacity_(capacity) {}

    std::optional<Value> get(const Key& key) {
        auto it = index_.find(key);
        if (it == index_.end()) return std::nullopt;
        order_.splice(order_.begin(), order_, it->second);
        return it->second->second;
    }

    void put(const Key& key, Value value) {
        auto it = index_.find(key);
        if (it != index_.end()) {
            it->second->second = std::move(value);
            order_.splice(order_.begin(), order_, it->second);
            return;
        }
        if (order_.size() == capacity_) {
            index_.erase(order_.back().first);
            order_.pop_back();
        }
        order_.emplace_front(key, std::move(value));
        index_[key] = order_.begin();
    }

    size_t size() const { return order_.size(); }

private:
    size_t capacity_;
    std::list<std::pair<Key, Value>> order_;
    std::unordered_map<Key, typename std::list<std::pair<Key, Value>>::iterator> index_;
};

class ThreadPool {
public:
    explicit ThreadPool(size_t workers) {
        for (size_t i = 0; i < workers; ++i) {
            threads_.emplace_back([this] { run(); });
        }
    }

    ~ThreadPool() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = true;
        }
        cv_.notify_all();
        for (auto& t : threads_) t.join();
    }

    void submit(std::function<void()> task) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            tasks_.push(std::move(task));
        }
        cv_.notify_one();
    }

private:
    void run() {
        while (true) {
            std::function<void()> task;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                cv_.wait(lock, [this] { return stopping_ || !tasks_.empty(); });
                if (stopping_ && tasks_.empty()) return;
                task = std::move(tasks_.front());
                tasks_.pop();
            }
            task();
        }
    }

    std::vector<std::thread> threads_;
    std::queue<std::function<void()>> tasks_;
    std::mutex mutex_;
    std::condition_variable cv_;
    bool stopping_ = false;
};

class Inventory {
public:
    explicit Inventory(size_t cache_size) : cache_(cache_size) {}

    void add(const Item& item) {
        std::lock_guard<std::mutex> lock(mutex_);
        auto& stored = items_[item.sku];
        if (stored.sku.empty()) {
            stored = item;
        } else {
            stored.quantity += item.quantity;
            stored.unit_price = item.unit_price;
        }
        cache_.put(item.sku, stored);
    }

    bool remove(const std::string& sku, int quantity) {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = items_.find(sku);
        if (it == items_.end() || it->second.quantity < quantity) return false;
        it->second.quantity -= quantity;
        cache_.put(sku, it->second);
        return true;
    }

    double total_value() const {
        std::lock_guard<std::mutex> lock(mutex_);
        double total = 0.0;
        for (const auto& [sku, item] : items_) {
            total += item.quantity * item.unit_price;
        }
        return total;
    }

    std::vector<Item> low_stock(int threshold) const {
        std::lock_guard<std::mutex> lock(mutex_);
        std::vector<Item> result;
        for (const auto& [sku, item] : items_) {
            if (item.quantity < threshold) result.push_back(item);
        }
        std::sort(result.begin(), result.end(),
                  [](const Item& a, const Item& b) { return a.quantity < b.quantity; });
        return result;
    }

private:
    mutable std::mutex mutex_;
    std::unordered_map<std::string, Item> items_;
    LruCache<std::string, Item> cache_;
};

}  // namespace inventory
)CPP";

const char* const kPython = R"PY("""Summarise web server access logs: requests per status, slowest paths, error bursts."""

from __future__ import annotations

import argparse
import collections
import dataclasses
import datetime as dt
import re
import statistics
import sys
from typing import Iterable, Iterator

LINE_RE = re.compile(
    r'(?P<ip>\S+) \S+ \S+ \[(?P<time>[^\]]+)\] "(?P<method>\S+) (?P<path>\S+) \S+" '
    r'(?P<status>\d{3}) (?P<size>\d+|-) (?P<duration>\d+\.\d+)'
)
TIME_FORMAT = "%d/%b/%Y:%H:%M:%S %z"


@dataclasses.dataclass(frozen=True)
class Request:
    ip: str
    time: dt.datetime
    method: str
    path: str
    status: int
    size: int
    duration: float


def parse_lines(lines: Iterable[str]) -> Iterator[Request]:
    for number, line in enumerate(lines, start=1):
        match = LINE_RE.match(line)
        if not match:
            print(f"skipping malformed line {number}", file=sys.stderr)
            continue
        size = match["size"]
        yield Request(
            ip=match["ip"],
            time=dt.datetime.strptime(match["time"], TIME_FORMAT),
            method=match["method"],
            path=match["path"].split("?", 1)[0],
            status=int(match["status"]),
            size=0 if size == "-" else int(size),
            duration=float(match["duration"]),
        )


def status_counts(requests: list[Request]) -> dict[int, int]:
    counts: dict[int, int] = collections.Counter(r.status for r in requests)
    return dict(sorted(counts.items()))


def slowest_paths(requests: list[Request], limit: int = 10) -> list[tuple[str, float, int]]:
    by_path: dict[str, list[float]] = collections.defaultdict(list)
    for r in requests:
        by_path[r.path].append(r.duration)
    ranked = [
        (path, statistics.quantiles(durations, n=20)[-1] if len(durations) > 1 else durations[0], len(durations))
        for path, durations in by_path.items()
    ]
    ranked.sort(key=lambda item: item[1], reverse=True)
    return ranked[:limit]


def error_bursts(requests: list[Request], window: dt.timedelta, threshold: int) -> list[tuple[dt.datetime, int]]:
    errors = sorted(r.time for r in requests if r.status >= 500)
    bursts: list[tuple[dt.datetime, int]] = []
    start = 0
    for end, moment in enumerate(errors):
        while moment - errors[start] > window:
            start += 1
        count = end - start + 1
        if count >= threshold and (not bursts or moment - bursts[-1][0] > window):
            bursts.append((errors[start], count))
    return bursts


def format_report(requests: list[Request], window_seconds: int, threshold: int) -> str:
    lines = [f"requests: {len(requests)}"]
    for status, count in status_counts(requests).items():
        lines.append(f"  {status}: {count}")
    lines.append("slowest paths (p95 seconds, count):")
    for path, p95, count in slowest_paths(requests):
        lines.append(f"  {p95:8.3f}  {count:6d}  {path}")
    bursts = error_bursts(requests, dt.timedelta(seconds=window_seconds), threshold)
    lines.append(f"error bursts (>= {threshold} errors in {window_seconds}s): {len(bursts)}")
    for moment, count in bursts:
        lines.append(f"  {moment.isoformat()}  {count}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logfile", type=argparse.FileType("r"))
    parser.add_argument("--window", type=int, default=60, help="burst window in seconds")
    parser.add_argument("--threshold", type=int, default=20, help="errors per window that count as a burst")
    args = parser.parse_args(argv)
    requests = list(parse_lines(args.logfile))
    if not requests:
        print("no requests parsed", file=sys.stderr)
        return 1
    print(format_report(requests, args.window, args.threshold))
    return 0


if __name__ == "__main__":
    sys.exit(main())
)PY";

const char* const kGo = R"GO(package ratelimit

import (
	"net"
	"net/http"
	"strconv"
	"sync"
	"time"
)

// Bucket is a token bucket: capacity tokens, refilled at rate tokens per second.
type Bucket struct {
	mu       sync.Mutex
	capacity float64
	rate     float64
	tokens   float64
	last     time.Time
}

func NewBucket(capacity, rate float64, now time.Time) *Bucket {
	return &Bucket{capacity: capacity, rate: rate, tokens: capacity, last: now}
}

// Take removes one token if available. It returns false and the wait until the next token otherwise.
func (b *Bucket) Take(now time.Time) (bool, time.Duration) {
	b.mu.Lock()
	defer b.mu.Unlock()
	elapsed := now.Sub(b.last).Seconds()
	if elapsed > 0 {
		b.tokens = min(b.capacity, b.tokens+elapsed*b.rate)
		b.last = now
	}
	if b.tokens >= 1 {
		b.tokens--
		return true, 0
	}
	missing := 1 - b.tokens
	return false, time.Duration(missing / b.rate * float64(time.Second))
}

// Limiter keeps one bucket per client key and forgets idle clients.
type Limiter struct {
	mu       sync.Mutex
	buckets  map[string]*entry
	capacity float64
	rate     float64
	idle     time.Duration
	clock    func() time.Time
}

type entry struct {
	bucket   *Bucket
	lastSeen time.Time
}

func NewLimiter(capacity, rate float64, idle time.Duration) *Limiter {
	return &Limiter{
		buckets:  make(map[string]*entry),
		capacity: capacity,
		rate:     rate,
		idle:     idle,
		clock:    time.Now,
	}
}

func (l *Limiter) Allow(key string) (bool, time.Duration) {
	now := l.clock()
	l.mu.Lock()
	e, ok := l.buckets[key]
	if !ok {
		e = &entry{bucket: NewBucket(l.capacity, l.rate, now)}
		l.buckets[key] = e
	}
	e.lastSeen = now
	l.mu.Unlock()
	return e.bucket.Take(now)
}

// Sweep removes buckets that have not been used for longer than the idle period.
func (l *Limiter) Sweep() int {
	now := l.clock()
	l.mu.Lock()
	defer l.mu.Unlock()
	removed := 0
	for key, e := range l.buckets {
		if now.Sub(e.lastSeen) > l.idle {
			delete(l.buckets, key)
			removed++
		}
	}
	return removed
}

// ClientKey identifies a client by API key header, falling back to the remote address.
func ClientKey(r *http.Request) string {
	if key := r.Header.Get("X-Api-Key"); key != "" {
		return "key:" + key
	}
	host, _, err := net.SplitHostPort(r.RemoteAddr)
	if err != nil {
		return "addr:" + r.RemoteAddr
	}
	return "addr:" + host
}

// Middleware rejects requests over the limit with 429 and a Retry-After header.
func Middleware(l *Limiter, next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		allowed, wait := l.Allow(ClientKey(r))
		if !allowed {
			seconds := int(wait.Seconds() + 0.999)
			w.Header().Set("Retry-After", strconv.Itoa(seconds))
			http.Error(w, "rate limit exceeded", http.StatusTooManyRequests)
			return
		}
		next.ServeHTTP(w, r)
	})
}

// StartSweeper runs Sweep periodically until stop is closed.
func StartSweeper(l *Limiter, every time.Duration, stop <-chan struct{}) {
	ticker := time.NewTicker(every)
	go func() {
		defer ticker.Stop()
		for {
			select {
			case <-ticker.C:
				l.Sweep()
			case <-stop:
				return
			}
		}
	}()
}
)GO";

const char* const kTs = R"TS(export interface Page<T> {
  items: T[];
  nextCursor?: string;
}

export interface Ticket {
  id: string;
  title: string;
  status: "open" | "in_progress" | "closed";
  assignee?: string;
  updatedAt: string;
}

export class HttpError extends Error {
  constructor(
    public readonly status: number,
    message: string,
  ) {
    super(message);
  }
}

export function debounce<A extends unknown[]>(fn: (...args: A) => void, waitMs: number): (...args: A) => void {
  let timer: ReturnType<typeof setTimeout> | undefined;
  return (...args: A) => {
    if (timer !== undefined) clearTimeout(timer);
    timer = setTimeout(() => {
      timer = undefined;
      fn(...args);
    }, waitMs);
  };
}

async function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

export class TicketClient {
  private readonly cache = new Map<string, { ticket: Ticket; fetchedAt: number }>();

  constructor(
    private readonly baseUrl: string,
    private readonly token: string,
    private readonly cacheTtlMs = 30_000,
  ) {}

  private async request<T>(path: string, init: RequestInit = {}, attempts = 3): Promise<T> {
    for (let attempt = 1; ; attempt++) {
      const response = await fetch(`${this.baseUrl}${path}`, {
        ...init,
        headers: {
          Authorization: `Bearer ${this.token}`,
          "Content-Type": "application/json",
          ...(init.headers ?? {}),
        },
      });
      if (response.ok) return (await response.json()) as T;
      const retryable = response.status === 429 || response.status >= 500;
      if (!retryable || attempt >= attempts) {
        throw new HttpError(response.status, await response.text());
      }
      const retryAfter = Number(response.headers.get("Retry-After") ?? "1");
      await sleep(Math.min(10_000, retryAfter * 1000 * attempt));
    }
  }

  async get(id: string): Promise<Ticket> {
    const cached = this.cache.get(id);
    if (cached && Date.now() - cached.fetchedAt < this.cacheTtlMs) return cached.ticket;
    const ticket = await this.request<Ticket>(`/tickets/${encodeURIComponent(id)}`);
    this.cache.set(id, { ticket, fetchedAt: Date.now() });
    return ticket;
  }

  async *list(status?: Ticket["status"]): AsyncGenerator<Ticket> {
    let cursor: string | undefined;
    do {
      const params = new URLSearchParams();
      if (status) params.set("status", status);
      if (cursor) params.set("cursor", cursor);
      const page = await this.request<Page<Ticket>>(`/tickets?${params.toString()}`);
      for (const ticket of page.items) {
        this.cache.set(ticket.id, { ticket, fetchedAt: Date.now() });
        yield ticket;
      }
      cursor = page.nextCursor;
    } while (cursor);
  }

  async assign(id: string, assignee: string): Promise<Ticket> {
    const ticket = await this.request<Ticket>(`/tickets/${encodeURIComponent(id)}`, {
      method: "PATCH",
      body: JSON.stringify({ assignee, status: "in_progress" }),
    });
    this.cache.set(id, { ticket, fetchedAt: Date.now() });
    return ticket;
  }
}

export async function countByAssignee(client: TicketClient): Promise<Map<string, number>> {
  const counts = new Map<string, number>();
  for await (const ticket of client.list("in_progress")) {
    const key = ticket.assignee ?? "unassigned";
    counts.set(key, (counts.get(key) ?? 0) + 1);
  }
  return counts;
}
)TS";

}  // namespace

const std::vector<SourceFile>& builtin_corpus() {
    static const std::vector<SourceFile> files = {
        {"src/inventory.cpp", kCpp},
        {"tools/logsummary.py", kPython},
        {"internal/ratelimit/ratelimit.go", kGo},
        {"web/src/tickets.ts", kTs},
    };
    return files;
}

std::vector<SourceFile> load_corpus(const std::string& dir, size_t max_files, size_t max_bytes) {
    namespace fs = std::filesystem;
    static const std::set<std::string> kExtensions = {".c", ".cc", ".cpp", ".h", ".hpp", ".py", ".go", ".ts",
                                                      ".js", ".java", ".rs", ".cs", ".kt", ".rb", ".php"};
    std::vector<SourceFile> out;
    std::vector<fs::path> paths;
    for (const auto& e : fs::recursive_directory_iterator(dir, fs::directory_options::skip_permission_denied)) {
        if (!e.is_regular_file() || kExtensions.count(e.path().extension().string()) == 0) continue;
        if (e.file_size() == 0 || e.file_size() > max_bytes) continue;
        paths.push_back(e.path());
    }
    std::sort(paths.begin(), paths.end());
    for (const auto& p : paths) {
        if (out.size() >= max_files) break;
        std::ifstream in(p, std::ios::binary);
        std::stringstream ss;
        ss << in.rdbuf();
        out.push_back({fs::relative(p, dir).string(), ss.str()});
    }
    if (out.empty()) throw std::runtime_error("no source files found under " + dir);
    return out;
}

std::vector<size_t> typing_positions(const std::string& text, size_t start, size_t max_positions) {
    std::vector<size_t> out;
    size_t i = std::min(start, text.size());
    while (i < text.size() && out.size() < max_positions) {
        // Skip whitespace, then a word; the request fires right after the word.
        while (i < text.size() && (text[i] == ' ' || text[i] == '\t' || text[i] == '\n')) ++i;
        while (i < text.size() && text[i] != ' ' && text[i] != '\t' && text[i] != '\n') ++i;
        if (i < text.size()) out.push_back(i);
    }
    return out;
}

size_t typing_start(const std::string& text, uint64_t seed) {
    if (text.size() < 8) return 0;
    const size_t lo = text.size() / 4;
    const size_t span = text.size() / 2;
    size_t pos = lo + static_cast<size_t>(seed * 2654435761u % (span == 0 ? 1 : span));
    while (pos > 0 && text[pos - 1] != '\n') --pos;
    return pos;
}

int line_indent(const std::string& text, size_t pos) {
    pos = std::min(pos, text.size());
    size_t line = pos;
    while (line > 0 && text[line - 1] != '\n') --line;
    int indent = 0;
    for (size_t i = line; i < text.size() && i < pos; ++i) {
        if (text[i] == ' ') ++indent;
        else if (text[i] == '\t') indent += 4;
        else break;
    }
    return indent;
}

}  // namespace opca::bench
