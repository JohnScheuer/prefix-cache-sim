#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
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

static std::vector<PrefixRequest> load_trace(
    const std::string& path,
    int32_t prefix_length,
    int32_t n_groups,
    double  shared_ratio)   // fallback para traces sem cls
{
    std::vector<PrefixRequest> reqs;
    std::ifstream fin(path);
    if (!fin.is_open()) { std::cerr << "Cannot open: " << path << "\n"; return reqs; }

    // Prefixos compartilhados por grupo (determinísticos)
    std::vector<std::vector<int32_t>> gp(n_groups);
    for (int g = 0; g < n_groups; ++g)
        for (int32_t t = 0; t < prefix_length; ++t)
            gp[g].push_back(10000 + g * 1000 + t);

    // Prompts canônicos por grupo (para classe repeat_gN)
    // Tamanho fixo = prefix_length * 2  (mesmo do workload_gen prompt_mean=256, prefix=128)
    int32_t canonical_len = prefix_length * 2;
    std::vector<std::vector<int32_t>> canonical(n_groups);
    for (int g = 0; g < n_groups; ++g)
        for (int32_t t = 0; t < canonical_len; ++t)
            canonical[g].push_back(10000 + g * 1000 + t);  // mesmo esquema do grupo

    std::string line;
    std::getline(fin, line); // header

    int64_t idx = 0;
    while (std::getline(fin, line)) {
        if (line.empty()) continue;
        std::istringstream ss(line);
        std::string f;

        std::getline(ss, f, ','); int64_t arrival = std::stoll(f);
        std::getline(ss, f, ','); int32_t prompt  = std::stoi(f);
        std::getline(ss, f, ','); int32_t gen     = std::stoi(f);
        std::getline(ss, f, ','); std::string cls = f;
        // trim \r se vier de Windows
        if (!cls.empty() && cls.back() == '\r') cls.pop_back();

        PrefixRequest req;
        req.arrival_tick = arrival;
        req.gen_tokens   = gen;
        req.cls          = cls;

        if (cls.rfind("repeat_g", 0) == 0) {
            // Prompt idêntico ao canônico → full hit após 1ª ocorrência
            int g = 0;
            try { g = std::stoi(cls.substr(8)); } catch (...) {}
            g = std::min(g, n_groups - 1);
            req.prompt_tokens = canonical[g];

        } else if (cls.rfind("shared_g", 0) == 0) {
            // Prefixo compartilhado + sufixo único
            int g = 0;
            try { g = std::stoi(cls.substr(8)); } catch (...) {}
            g = std::min(g, n_groups - 1);
            req.prompt_tokens = gp[g];
            int32_t suffix = prompt - prefix_length;
            if (suffix < 0) suffix = 0;
            for (int32_t t = 0; t < suffix; ++t)
                req.prompt_tokens.push_back(
                    static_cast<int32_t>(50000 + idx * 1000 + t));

        } else {
            // unique — fallback por shared_ratio
            bool shares = (static_cast<double>(idx % 100) / 100.0) < shared_ratio;
            if (shares && n_groups > 0) {
                int g = static_cast<int>(idx % n_groups);
                req.prompt_tokens = gp[g];
                int32_t suffix = prompt - prefix_length;
                if (suffix < 0) suffix = 0;
                for (int32_t t = 0; t < suffix; ++t)
                    req.prompt_tokens.push_back(
                        static_cast<int32_t>(50000 + idx * 1000 + t));
            } else {
                for (int32_t t = 0; t < prompt; ++t)
                    req.prompt_tokens.push_back(
                        static_cast<int32_t>(90000 + idx * 1000 + t));
            }
        }

        reqs.push_back(std::move(req));
        ++idx;
    }
    return reqs;
}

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
        f << r.tick            << ","
          << r.active_seqs     << ","
          << r.queued          << ","
          << r.cache_pages_used << ","
          << r.alloc_free_pages << ","
          << r.cache_tokens    << ","
          << r.cum_full_hits   << ","
          << r.cum_partial_hits << ","
          << r.cum_misses      << ","
          << std::scientific << std::setprecision(6)
          << r.cum_prefill_saved_s << ","
          << r.cum_evictions   << "\n";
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
"  --max-ticks N           [10000]\n"
"  --max-active N          [32]\n"
"  --tick-us N             Microseconds per tick [100]\n"
"  --gpu-tflops F          [312]\n"
"  --flops-per-token F     [2e6]\n"
"  --prefix-length N       [128]\n"
"  --n-prefix-groups N     [5]\n"
"  --shared-ratio F        [0.7] (fallback para traces sem cls)\n"
"  --seed N                [42]\n";
        return 0;
    }

    std::string trace = get_arg(argc, argv, "--trace", "");
    if (trace.empty()) { std::cerr << "--trace required\n"; return 1; }

    PrefixSimConfig cfg;
    cfg.max_ticks         = std::stoll (get_arg(argc, argv, "--max-ticks",       "10000"));
    cfg.max_active_seqs   = std::stoi  (get_arg(argc, argv, "--max-active",      "32"));
    cfg.base_tick_seconds = std::stod  (get_arg(argc, argv, "--tick-us",         "100")) * 1e-6;
    cfg.total_pages       = std::stoi  (get_arg(argc, argv, "--total-pages",     "2048"));
    cfg.page_bytes        = std::stoi  (get_arg(argc, argv, "--page-bytes",      "4096"));
    cfg.tokens_per_page   = std::stoi  (get_arg(argc, argv, "--tokens-per-page", "16"));
    cfg.cache_max_pages   = std::stoi  (get_arg(argc, argv, "--cache-max-pages", "512"));
    cfg.gpu_tflops        = std::stod  (get_arg(argc, argv, "--gpu-tflops",      "312"));
    cfg.flops_per_token   = std::stod  (get_arg(argc, argv, "--flops-per-token", "2e6"));
    cfg.eviction_policy   = get_arg(argc, argv, "--strategy", "LRU");
    cfg.seed              = std::stoull(get_arg(argc, argv, "--seed", "42"));

    int32_t prefix_length = std::stoi(get_arg(argc, argv, "--prefix-length",   "128"));
    int32_t n_groups      = std::stoi(get_arg(argc, argv, "--n-prefix-groups", "5"));
    double  shared_ratio  = std::stod(get_arg(argc, argv, "--shared-ratio",    "0.7"));
    std::string out_pfx   = get_arg(argc, argv, "--out", "results/run");

    auto requests = load_trace(trace, prefix_length, n_groups, shared_ratio);
    if (requests.empty()) { std::cerr << "No requests loaded\n"; return 1; }

    std::cerr << "Loaded " << requests.size() << " requests"
              << "  policy="          << cfg.eviction_policy
              << "  cache_max_pages=" << cfg.cache_max_pages << "\n";

    std::vector<PrefixTimeSeriesRow> ts;
    auto summary = run_prefix_sim(cfg, requests, ts);

    write_summary   (out_pfx + "_summary.csv",    summary, cfg);
    write_timeseries(out_pfx + "_timeseries.csv", ts);

    std::cout << "=== Done ===\n"
              << "  total_requests  " << summary.total_requests << "\n"
              << "  full_hits       " << summary.full_hits
              << "  (" << std::fixed << std::setprecision(1)
              << summary.hit_rate * 100.0 << "%)\n"
              << "  partial_hits    " << summary.partial_hits
              << "  (" << summary.partial_hit_rate * 100.0 << "%)\n"
              << "  misses          " << summary.misses          << "\n"
              << "  evictions       " << summary.evictions       << "\n"
              << "  prefill_saved   " << std::scientific << std::setprecision(3)
              << summary.prefill_saved_s << " s\n"
              << "  cache_util      " << std::fixed
              << summary.memory_utilization * 100.0 << "%\n"
              << "  p50             " << std::scientific << summary.p50_s << " s\n"
              << "  p95             " << summary.p95_s << " s\n"
              << "  p99             " << summary.p99_s << " s\n";
    return 0;
}
