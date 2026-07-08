#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include "cache_policy.hpp"

struct PrefixRequest {
    int64_t              arrival_tick;
    std::vector<int32_t> prompt_tokens;
    int32_t              gen_tokens;
    std::string          cls;
};

struct PrefixSimConfig {
    int64_t     max_ticks          = 10000;
    int32_t     max_active_seqs    = 32;
    double      base_tick_seconds  = 100e-6;
    int32_t     total_pages        = 2048;
    int32_t     page_bytes         = 4096;
    int32_t     tokens_per_page    = 16;
    double      gpu_tflops         = 312.0;
    double      flops_per_token    = 2.0e6;
    int32_t     cache_max_pages    = 512;
    std::string eviction_policy    = "LRU";
    double      size_lru_alpha     = 5.0;
    uint64_t    seed               = 42;
};

// Per-request latency breakdown (must be declared before PrefixSimSummary)
struct PrefixRequestLatency {
    int64_t     request_idx;
    std::string cls;
    double      ttft_s;              // arrival → first token
    double      queue_delay_s;       // arrival → admission
    double      prefill_time_s;      // prefill computation
    double      total_latency_s;     // arrival → last token
    int32_t     prompt_tokens;
    int32_t     gen_tokens;
    int32_t     matched_tokens;      // from cache
    bool        full_hit;
    bool        partial_hit;
};

struct PrefixSimSummary {
    int64_t total_requests     = 0;
    int64_t full_hits          = 0;
    int64_t partial_hits       = 0;
    int64_t misses             = 0;
    double  hit_rate           = 0.0;
    double  partial_hit_rate   = 0.0;
    double  prefill_saved_s    = 0.0;
    int64_t evictions          = 0;
    double  memory_utilization = 0.0;
    int64_t total_cached_tokens = 0;
    int32_t total_cached_pages  = 0;
    std::vector<double> latencies_s;
    double  p50_s = 0.0;
    double  p95_s = 0.0;
    double  p99_s = 0.0;
    // Per-request breakdown for TTFT analysis
    std::vector<PrefixRequestLatency> per_request;
};

struct PrefixTimeSeriesRow {
    int64_t tick;
    int32_t active_seqs;
    int32_t queued;
    int32_t cache_pages_used;
    int32_t alloc_free_pages;
    int64_t cache_tokens;
    int64_t cum_full_hits;
    int64_t cum_partial_hits;
    int64_t cum_misses;
    double  cum_prefill_saved_s;
    int64_t cum_evictions;
};

PrefixSimSummary run_prefix_sim(
    const PrefixSimConfig& cfg,
    const std::vector<PrefixRequest>& requests,
    std::vector<PrefixTimeSeriesRow>& timeseries);
