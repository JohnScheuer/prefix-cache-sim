#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>
#include "simulator.hpp"

static std::string get_arg(int argc, char** argv,
                           const std::string& flag,
                           const std::string& def = "") {
    for (int i = 1; i < argc - 1; ++i)
        if (std::string(argv[i]) == flag) return argv[i + 1];
    return def;
}
static bool has_flag(int argc, char** argv, const std::string& flag) {
    for (int i = 1; i < argc; ++i)
        if (std::string(argv[i]) == flag) return true;
    return false;
}

// ── Token generation helpers ──────────────────────────────
// Deterministic token IDs so that:
//   - Same session+turn always produces same tokens
//   - Turn k includes all tokens from turns 0..k-1

static std::vector<int32_t> make_system_prompt(int group, int32_t length) {
    std::vector<int32_t> tokens;
    tokens.reserve(length);
    for (int32_t t = 0; t < length; ++t)
        tokens.push_back(10000 + group * 1000 + t);
    return tokens;
}

static std::vector<int32_t> make_user_msg(int session, int turn, int32_t length) {
    std::vector<int32_t> tokens;
    tokens.reserve(length);
    int32_t base = 200000 + session * 10000 + turn * 500;
    for (int32_t t = 0; t < length; ++t)
        tokens.push_back(base + t);
    return tokens;
}

static std::vector<int32_t> make_asst_msg(int session, int turn, int32_t length) {
    std::vector<int32_t> tokens;
    tokens.reserve(length);
    int32_t base = 400000 + session * 10000 + turn * 500;
    for (int32_t t = 0; t < length; ++t)
        tokens.push_back(base + t);
    return tokens;
}

// ── Trace structures ─────────────────────────────────────
struct TraceRow {
    int64_t     arrival_tick;
    int32_t     prompt_tokens;  // count
    int32_t     gen_tokens;
    std::string cls;
    int         session_id;
    int         turn;
};

static std::vector<TraceRow> read_trace_csv(const std::string& path) {
    std::vector<TraceRow> rows;
    std::ifstream fin(path);
    if (!fin.is_open()) { std::cerr << "Cannot open: " << path << "\n"; return rows; }

    std::string line;
    std::getline(fin, line); // header

    while (std::getline(fin, line)) {
        if (line.empty()) continue;
        if (!line.empty() && line.back() == '\r') line.pop_back();

        std::istringstream ss(line);
        std::string f;
        TraceRow row;

        std::getline(ss, f, ','); row.arrival_tick  = std::stoll(f);
        std::getline(ss, f, ','); row.prompt_tokens = std::stoi(f);
        std::getline(ss, f, ','); row.gen_tokens    = std::stoi(f);
        std::getline(ss, f, ','); row.cls           = f;
        std::getline(ss, f, ','); row.session_id    = std::stoi(f);
        std::getline(ss, f, ','); row.turn          = std::stoi(f);

        rows.push_back(std::move(row));
    }
    return rows;
}

static int extract_group(const std::string& cls) {
    // Extract group number from "multi_s3_g2", "shared_g1", "repeat_g0"
    auto pos = cls.rfind('g');
    if (pos != std::string::npos && pos + 1 < cls.size()) {
        try { return std::stoi(cls.substr(pos + 1)); } catch (...) {}
    }
    return 0;
}

static std::vector<PrefixRequest> build_requests(
    const std::vector<TraceRow>& trace,
    int32_t prefix_length,
    int32_t n_groups,
    int32_t user_msg_tokens,
    double  shared_ratio)
{
    std::vector<PrefixRequest> reqs;
    reqs.reserve(trace.size());

    // Track generated assistant responses per (session, turn)
    // so turn k can include assistant outputs from turns 0..k-1
    // Key: session_id → vector of (user_tokens, gen_tokens) per turn
    struct TurnInfo {
        int32_t user_len;
        int32_t asst_len;
    };
    std::unordered_map<int, std::vector<TurnInfo>> session_history;

    // Canonical prompts for single-turn repeat
    std::vector<std::vector<int32_t>> canonical(n_groups);
    for (int g = 0; g < n_groups; ++g) {
        for (int32_t t = 0; t < prefix_length * 2; ++t)
            canonical[g].push_back(10000 + g * 1000 + t);
    }

    // Shared prefixes
    std::vector<std::vector<int32_t>> shared_pfx(n_groups);
    for (int g = 0; g < n_groups; ++g)
        shared_pfx[g] = make_system_prompt(g, prefix_length);

    int64_t idx = 0;
    for (const auto& row : trace) {
        PrefixRequest req;
        req.arrival_tick = row.arrival_tick;
        req.gen_tokens   = row.gen_tokens;
        req.cls          = row.cls;

        bool is_multi  = (row.cls.rfind("multi_", 0) == 0);
        bool is_repeat = (row.cls.rfind("repeat_", 0) == 0);
        bool is_shared = (row.cls.rfind("shared_", 0) == 0);

        if (is_multi) {
            // ── Multi-turn ──────────────────────────────
            int group   = extract_group(row.cls);
            int session = row.session_id;
            int turn    = row.turn;

            // System prompt (shared across sessions of same group)
            req.prompt_tokens = make_system_prompt(
                group % n_groups, prefix_length);

            // Append history: user_i + assistant_i for turns 0..turn-1
            auto& hist = session_history[session];
            for (size_t t = 0; t < hist.size() && static_cast<int>(t) < turn; ++t) {
                auto u = make_user_msg(session, static_cast<int>(t), hist[t].user_len);
                auto a = make_asst_msg(session, static_cast<int>(t), hist[t].asst_len);
                req.prompt_tokens.insert(req.prompt_tokens.end(), u.begin(), u.end());
                req.prompt_tokens.insert(req.prompt_tokens.end(), a.begin(), a.end());
            }

            // Current user message
            // Infer user_len: prompt_tokens_count - system - history
            int32_t history_len = static_cast<int32_t>(req.prompt_tokens.size());
            int32_t user_len = row.prompt_tokens - history_len;
            if (user_len < 1) user_len = user_msg_tokens;  // fallback

            auto user = make_user_msg(session, turn, user_len);
            req.prompt_tokens.insert(req.prompt_tokens.end(),
                                     user.begin(), user.end());

            // Record this turn's info for future turns
            if (static_cast<int>(hist.size()) <= turn)
                hist.resize(turn + 1);
            hist[turn] = {user_len, row.gen_tokens};

        } else if (is_repeat) {
            int g = extract_group(row.cls) % n_groups;
            req.prompt_tokens = canonical[g];

        } else if (is_shared) {
            int g = extract_group(row.cls) % n_groups;
            req.prompt_tokens = shared_pfx[g];
            int32_t suffix = row.prompt_tokens - prefix_length;
            if (suffix < 0) suffix = 0;
            for (int32_t t = 0; t < suffix; ++t)
                req.prompt_tokens.push_back(
                    static_cast<int32_t>(50000 + idx * 1000 + t));

        } else {
            // unique — fallback
            bool shares = (static_cast<double>(idx % 100) / 100.0) < shared_ratio;
            if (shares && n_groups > 0) {
                int g = static_cast<int>(idx % n_groups);
                req.prompt_tokens = shared_pfx[g];
                int32_t suffix = row.prompt_tokens - prefix_length;
                if (suffix < 0) suffix = 0;
                for (int32_t t = 0; t < suffix; ++t)
                    req.prompt_tokens.push_back(
                        static_cast<int32_t>(50000 + idx * 1000 + t));
            } else {
                for (int32_t t = 0; t < row.prompt_tokens; ++t)
                    req.prompt_tokens.push_back(
                        static_cast<int32_t>(90000 + idx * 1000 + t));
            }
        }

        reqs.push_back(std::move(req));
        ++idx;
    }
    return reqs;
}

// ── Output writers ────────────────────────────────────────

static void write_summary(const std::string& path,
                           const PrefixSimSummary& s,
                           const PrefixSimConfig& cfg)
{
    std::ofstream f(path);
    f << "metric,value\n"
      << "total_requests,"     << s.total_requests      << "\n"
      << "full_hits,"          << s.full_hits           << "\n"
      << "partial_hits,"       << s.partial_hits        << "\n"
      << "misses,"             << s.misses              << "\n"
      << "hit_rate,"           << std::fixed << std::setprecision(6)
                               << s.hit_rate            << "\n"
      << "partial_hit_rate,"   << s.partial_hit_rate    << "\n"
      << "prefill_saved_s,"    << std::scientific << std::setprecision(6)
                               << s.prefill_saved_s     << "\n"
      << "evictions,"          << s.evictions           << "\n"
      << "memory_utilization," << std::fixed << std::setprecision(4)
                               << s.memory_utilization  << "\n"
      << "cached_pages,"       << s.total_cached_pages  << "\n"
      << "cached_tokens,"      << s.total_cached_tokens << "\n"
      << "p50_s,"              << std::scientific << s.p50_s << "\n"
      << "p95_s,"              << s.p95_s               << "\n"
      << "p99_s,"              << s.p99_s               << "\n"
      << "eviction_policy,"    << cfg.eviction_policy   << "\n"
      << "cache_max_pages,"    << cfg.cache_max_pages   << "\n"
      << "total_pages,"        << cfg.total_pages       << "\n";
}

static void write_timeseries(const std::string& path,
                              const std::vector<PrefixTimeSeriesRow>& ts)
{
    std::ofstream f(path);
    f << "tick,active_seqs,queued,cache_pages_used,alloc_free_pages,"
         "cache_tokens,cum_full_hits,cum_partial_hits,cum_misses,"
         "cum_prefill_saved_s,cum_evictions\n";
    for (const auto& r : ts)
        f << r.tick << "," << r.active_seqs << "," << r.queued << ","
          << r.cache_pages_used << "," << r.alloc_free_pages << ","
          << r.cache_tokens << "," << r.cum_full_hits << ","
          << r.cum_partial_hits << "," << r.cum_misses << ","
          << std::scientific << std::setprecision(6)
          << r.cum_prefill_saved_s << "," << r.cum_evictions << "\n";
}

// ── Main ──────────────────────────────────────────────────

static void write_latencies(const std::string& path,
                             const std::vector<PrefixRequestLatency>& lats)
{
    std::ofstream f(path);
    f << "request_idx,cls,ttft_s,queue_delay_s,prefill_time_s,"
         "total_latency_s,prompt_tokens,gen_tokens,matched_tokens,"
         "full_hit,partial_hit\n";
    for (const auto& l : lats) {
        f << l.request_idx << "," << l.cls << ","
          << std::scientific << std::setprecision(6)
          << l.ttft_s << "," << l.queue_delay_s << ","
          << l.prefill_time_s << "," << l.total_latency_s << ","
          << l.prompt_tokens << "," << l.gen_tokens << ","
          << l.matched_tokens << ","
          << (l.full_hit ? 1 : 0) << "," << (l.partial_hit ? 1 : 0) << "\n";
    }
}

int main(int argc, char** argv) {
    if (has_flag(argc, argv, "--help") || has_flag(argc, argv, "-h")) {
        std::cout <<
"prefix_cache_sim\n"
"  --trace PATH            Input trace CSV (required)\n"
"  --out PREFIX            Output prefix [results/run]\n"
"  --strategy STR          LRU|LFU|FIFO|SizeLRU [LRU]\n"
"  --cache-max-pages N     Max prefix cache pages [512]\n"
"  --total-pages N         Total physical pages [2048]\n"
"  --page-bytes N          Bytes per page [4096]\n"
"  --tokens-per-page N     Tokens per page [16]\n"
"  --max-ticks N           [50000]\n"
"  --max-active N          [32]\n"
"  --tick-us N             Microseconds per tick [100]\n"
"  --gpu-tflops F          [312]\n"
"  --flops-per-token F     [2e6]\n"
"  --prefix-length N       [128]\n"
"  --n-prefix-groups N     [5]\n"
"  --user-msg-tokens N     [32] (fallback for multi-turn)\n"
"  --shared-ratio F        [0.7] (fallback for traces without cls)\n"
"  --seed N                [42]\n"
"  --size-lru-alpha F      [100.0] (SizeLRU: peso do page_count no score)\n";
        return 0;
    }

    std::string trace = get_arg(argc, argv, "--trace", "");
    if (trace.empty()) { std::cerr << "--trace required\n"; return 1; }

    PrefixSimConfig cfg;
    cfg.max_ticks         = std::stoll (get_arg(argc, argv, "--max-ticks",       "50000"));
    cfg.max_active_seqs   = std::stoi  (get_arg(argc, argv, "--max-active",      "32"));
    cfg.base_tick_seconds = std::stod  (get_arg(argc, argv, "--tick-us",         "100")) * 1e-6;
    cfg.total_pages       = std::stoi  (get_arg(argc, argv, "--total-pages",     "2048"));
    cfg.page_bytes        = std::stoi  (get_arg(argc, argv, "--page-bytes",      "4096"));
    cfg.tokens_per_page   = std::stoi  (get_arg(argc, argv, "--tokens-per-page", "16"));
    cfg.cache_max_pages   = std::stoi  (get_arg(argc, argv, "--cache-max-pages", "512"));
    cfg.gpu_tflops        = std::stod  (get_arg(argc, argv, "--gpu-tflops",      "312"));
    cfg.flops_per_token   = std::stod  (get_arg(argc, argv, "--flops-per-token", "2e6"));
    cfg.eviction_policy   = get_arg(argc, argv, "--strategy", "LRU");
    cfg.seed              = std::stoull(get_arg(argc, argv, "--seed",            "42"));
    cfg.size_lru_alpha    = std::stod  (get_arg(argc, argv, "--size-lru-alpha",  "100.0"));

    int32_t prefix_length   = std::stoi(get_arg(argc, argv, "--prefix-length",     "128"));
    int32_t n_groups        = std::stoi(get_arg(argc, argv, "--n-prefix-groups",   "5"));
    int32_t user_msg_tokens = std::stoi(get_arg(argc, argv, "--user-msg-tokens",   "32"));
    double  shared_ratio    = std::stod(get_arg(argc, argv, "--shared-ratio",      "0.7"));
    std::string out_pfx     = get_arg(argc, argv, "--out", "results/run");

    // Read CSV
    auto trace_rows = read_trace_csv(trace);
    if (trace_rows.empty()) { std::cerr << "No rows in trace\n"; return 1; }

    // Build requests with token IDs
    auto requests = build_requests(trace_rows, prefix_length, n_groups,
                                   user_msg_tokens, shared_ratio);
    if (requests.empty()) { std::cerr << "No requests built\n"; return 1; }

    // Stats
    int n_multi = 0, n_single = 0;
    for (const auto& r : requests) {
        if (r.cls.rfind("multi_", 0) == 0) ++n_multi; else ++n_single;
    }

    std::cerr << "Loaded " << requests.size() << " requests"
              << " (multi=" << n_multi << " single=" << n_single << ")"
              << "  policy=" << cfg.eviction_policy
              << "  cache=" << cfg.cache_max_pages << "\n";

    // Simulate
    std::vector<PrefixTimeSeriesRow> ts;
    auto summary = run_prefix_sim(cfg, requests, ts);

    write_summary   (out_pfx + "_summary.csv",    summary, cfg);
    write_timeseries(out_pfx + "_timeseries.csv", ts);
    write_latencies (out_pfx + "_latencies.csv",  summary.per_request);

    std::cout << "=== Done ===\n"
              << "  total_requests  " << summary.total_requests << "\n"
              << "  full_hits       " << summary.full_hits
              << "  (" << std::fixed << std::setprecision(1)
              << summary.hit_rate * 100.0 << "%)\n"
              << "  partial_hits    " << summary.partial_hits
              << "  (" << summary.partial_hit_rate * 100.0 << "%)\n"
              << "  misses          " << summary.misses << "\n"
              << "  evictions       " << summary.evictions << "\n"
              << "  prefill_saved   " << std::scientific << std::setprecision(3)
              << summary.prefill_saved_s << " s\n"
              << "  cache_util      " << std::fixed
              << summary.memory_utilization * 100.0 << "%\n"
              << "  p50             " << std::scientific << summary.p50_s << " s\n"
              << "  p95             " << summary.p95_s << " s\n"
              << "  p99             " << summary.p99_s << " s\n";
    return 0;
}
