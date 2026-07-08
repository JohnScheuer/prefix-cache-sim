#include "simulator.hpp"
#include "allocator.hpp"
#include <algorithm>
#include <cmath>
#include <deque>
#include <memory>

struct ActiveSeq {
    int64_t              seq_id;
    int32_t              remaining_gen;
    int32_t              orig_gen;
    double               prefill_time_s;
    int64_t              arrival_tick;
    int64_t              start_tick;   // admission tick
    std::vector<int32_t> page_list;
    // For per-request latency tracking:
    std::string          cls;
    int32_t              prompt_tokens;
    int32_t              matched_tokens;
    bool                 full_hit;
    bool                 partial_hit;
};

static std::unique_ptr<IEvictionPolicy> make_policy(const std::string& name, double alpha) {
    if (name == "LRU")     return std::make_unique<LRUEviction>();
    if (name == "LFU")     return std::make_unique<LFUEviction>();
    if (name == "FIFO")    return std::make_unique<FIFOEviction>();
    if (name == "SizeLRU") return std::make_unique<SizeLRUEviction>(alpha);
    return std::make_unique<LRUEviction>();
}

static double percentile(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    double idx  = p / 100.0 * static_cast<double>(v.size() - 1);
    size_t lo   = static_cast<size_t>(std::floor(idx));
    size_t hi   = std::min(lo + 1, v.size() - 1);
    double frac = idx - static_cast<double>(lo);
    return v[lo] * (1.0 - frac) + v[hi] * frac;
}

PrefixSimSummary run_prefix_sim(
    const PrefixSimConfig& cfg,
    const std::vector<PrefixRequest>& requests,
    std::vector<PrefixTimeSeriesRow>& timeseries)
{
    PageAllocator alloc(cfg.total_pages, cfg.page_bytes, cfg.seed);
    RadixTree     tree(cfg.tokens_per_page);
    auto          policy = make_policy(cfg.eviction_policy, cfg.size_lru_alpha);

    PrefixSimSummary   summary;
    std::deque<size_t> queue;
    std::vector<ActiveSeq> active;
    size_t next_req = 0;

    int64_t cum_full = 0, cum_partial = 0, cum_miss = 0, cum_evict = 0;
    double  cum_saved = 0.0;
    double  gpu_flops = cfg.gpu_tflops * 1e12;

    // ── Parâmetro: quantos tokens inserir no cache por request ──
    // Estratégia: inserir o prompt inteiro alinhado a página.
    // Para evitar cachear lixo, o caller já filtra os tokens
    // via classes repeat/shared/unique no load_trace.
    // O simulador insere tudo que recebe — a qualidade do cache
    // depende de quais tokens chegam no prompt_tokens.

    for (int64_t tick = 0; tick < cfg.max_ticks; ++tick) {

        // 1. Arrivals
        while (next_req < requests.size() &&
               requests[next_req].arrival_tick <= tick)
        { queue.push_back(next_req++); }

        // 2. Admit
        while (!queue.empty() &&
               static_cast<int32_t>(active.size()) < cfg.max_active_seqs)
        {
            size_t ri = queue.front(); queue.pop_front();
            const auto& req = requests[ri];

            // Lookup
            auto lkp = tree.lookup(req.prompt_tokens,
                                   cfg.flops_per_token, gpu_flops);
            tree.touch(lkp.matched_node_ids, tick);

            // Classify
            if      (lkp.is_full_hit)        ++cum_full;
            else if (lkp.matched_tokens > 0) ++cum_partial;
            else                             ++cum_miss;
            cum_saved += lkp.prefill_saved_s;

            // Prefill cost
            int32_t remaining_tokens = static_cast<int32_t>(req.prompt_tokens.size())
                                       - lkp.matched_tokens;
            double prefill_s = 0.0;
            if (remaining_tokens > 0 && gpu_flops > 0.0)
                prefill_s = static_cast<double>(remaining_tokens) *
                            static_cast<double>(remaining_tokens) *
                            cfg.flops_per_token / gpu_flops;

            // ── Cache insertion ───────────────────────────────────
            // Só inserimos se não é full hit.
            // Inserimos apenas os tokens page-aligned do prompt
            // (descarta o fragmento final < tokens_per_page).
            // Eviction acontece só se o cache estiver cheio.
            if (!lkp.is_full_hit) {
                int32_t total = static_cast<int32_t>(req.prompt_tokens.size());
                // Alinha para baixo ao múltiplo de tokens_per_page
                int32_t aligned_end = (total / cfg.tokens_per_page)
                                      * cfg.tokens_per_page;

                if (aligned_end > lkp.matched_tokens) {
                    // Subvetor page-aligned
                    std::vector<int32_t> to_insert(
                        req.prompt_tokens.begin(),
                        req.prompt_tokens.begin() + aligned_end);

                    // Páginas novas necessárias
                    int32_t pages_new =
                        (aligned_end - lkp.matched_tokens) / cfg.tokens_per_page;

                    // Evict se necessário
                    int32_t room = cfg.cache_max_pages - tree.total_cached_pages();
                    if (room < pages_new) {
                        int32_t evicted = policy->evict(
                            tree, alloc, pages_new - room);
                        if (evicted > 0) { ++cum_evict; ++summary.evictions; }
                    }

                    tree.insert(to_insert, tick, alloc,
                                static_cast<int64_t>(ri));
                }
            }

            // Gen page
            ActiveSeq seq;
            seq.seq_id         = static_cast<int64_t>(ri);
            seq.remaining_gen  = req.gen_tokens;
            seq.orig_gen       = req.gen_tokens;
            seq.prefill_time_s = prefill_s;
            seq.arrival_tick   = req.arrival_tick;
            seq.start_tick     = tick;
            seq.cls            = req.cls;
            seq.prompt_tokens  = static_cast<int32_t>(req.prompt_tokens.size());
            seq.matched_tokens = lkp.matched_tokens;
            seq.full_hit       = lkp.is_full_hit;
            seq.partial_hit    = (!lkp.is_full_hit && lkp.matched_tokens > 0);
            auto p = alloc.alloc_page(seq.seq_id, 0);
            if (p) seq.page_list.push_back(*p);
            active.push_back(std::move(seq));
        }

        // 3. Decode
        for (auto it = active.begin(); it != active.end(); ) {
            it->remaining_gen--;
            if (it->remaining_gen <= 0) {
                double decode_s = static_cast<double>(tick - it->start_tick + 1)
                                  * cfg.base_tick_seconds;
                double total = it->prefill_time_s + decode_s;
                summary.latencies_s.push_back(total);

                // Per-request latency
                PrefixRequestLatency lat;
                lat.request_idx     = it->seq_id;
                lat.cls             = it->cls;
                lat.queue_delay_s   = static_cast<double>(it->start_tick - it->arrival_tick)
                                      * cfg.base_tick_seconds;
                lat.prefill_time_s  = it->prefill_time_s;
                // TTFT = queue + prefill + 1 tick (first token decode)
                lat.ttft_s          = lat.queue_delay_s + it->prefill_time_s
                                      + cfg.base_tick_seconds;
                lat.total_latency_s = static_cast<double>(tick - it->arrival_tick + 1)
                                      * cfg.base_tick_seconds
                                      + it->prefill_time_s;
                lat.prompt_tokens   = it->prompt_tokens;
                lat.gen_tokens      = it->orig_gen;
                lat.matched_tokens  = it->matched_tokens;
                lat.full_hit        = it->full_hit;
                lat.partial_hit     = it->partial_hit;
                summary.per_request.push_back(std::move(lat));

                for (int32_t phys : it->page_list) alloc.free_page(phys);
                it = active.erase(it);
            } else { ++it; }
        }

        // 4. Time series
        PrefixTimeSeriesRow row;
        row.tick                = tick;
        row.active_seqs         = static_cast<int32_t>(active.size());
        row.queued              = static_cast<int32_t>(queue.size());
        row.cache_pages_used    = tree.total_cached_pages();
        row.alloc_free_pages    = alloc.free_pages();
        row.cache_tokens        = tree.total_cached_tokens();
        row.cum_full_hits       = cum_full;
        row.cum_partial_hits    = cum_partial;
        row.cum_misses          = cum_miss;
        row.cum_prefill_saved_s = cum_saved;
        row.cum_evictions       = cum_evict;
        timeseries.push_back(row);

        if (next_req >= requests.size() && queue.empty() && active.empty()) break;
    }

    // Summary
    summary.total_requests      = cum_full + cum_partial + cum_miss;
    summary.full_hits           = cum_full;
    summary.partial_hits        = cum_partial;
    summary.misses              = cum_miss;
    double tot = static_cast<double>(summary.total_requests);
    summary.hit_rate         = tot > 0 ? static_cast<double>(cum_full)    / tot : 0.0;
    summary.partial_hit_rate = tot > 0 ? static_cast<double>(cum_partial) / tot : 0.0;
    summary.prefill_saved_s     = cum_saved;
    summary.total_cached_tokens = tree.total_cached_tokens();
    summary.total_cached_pages  = tree.total_cached_pages();
    summary.memory_utilization  = cfg.cache_max_pages > 0
        ? static_cast<double>(tree.total_cached_pages()) / cfg.cache_max_pages : 0.0;
    summary.p50_s = percentile(summary.latencies_s, 50.0);
    summary.p95_s = percentile(summary.latencies_s, 95.0);
    summary.p99_s = percentile(summary.latencies_s, 99.0);
    return summary;
}
