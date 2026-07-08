#pragma once
#include <cstdint>
#include <unordered_map>
#include <vector>
#include "block_table.hpp"

struct PrefixNode {
    int64_t                              node_id      = 0;
    std::vector<int32_t>                 token_ids;
    BlockTable                           kv_table;
    int64_t                              last_access  = 0;
    int64_t                              access_count = 0;
    int64_t                              insert_tick  = 0;
    bool                                 evicted      = false;
    int64_t                              parent_id    = -1;
    std::unordered_map<int32_t, int64_t> children;

    [[nodiscard]] int32_t token_count() const { return static_cast<int32_t>(token_ids.size()); }
    [[nodiscard]] int32_t page_count()  const { return static_cast<int32_t>(kv_table.l2p.size()); }
    [[nodiscard]] bool    is_leaf()     const { return children.empty(); }
};

struct PrefixLookupResult {
    int32_t              matched_tokens  = 0;
    int32_t              cached_pages    = 0;
    bool                 is_full_hit     = false;
    double               prefill_saved_s = 0.0;
    std::vector<int64_t> matched_node_ids;
};

class PageAllocator;

class RadixTree {
public:
    explicit RadixTree(int32_t tokens_per_page);

    [[nodiscard]] PrefixLookupResult lookup(
        const std::vector<int32_t>& prompt_tokens,
        double flops_per_token,
        double gpu_flops) const;

    int32_t insert(const std::vector<int32_t>& prompt_tokens,
                   int64_t tick,
                   PageAllocator& alloc,
                   int64_t seq_id);

    void touch(const std::vector<int64_t>& node_ids, int64_t tick);
    int32_t evict_node(int64_t node_id, PageAllocator& alloc);

    [[nodiscard]] std::vector<int64_t> leaf_node_ids() const;
    [[nodiscard]] std::vector<int64_t> all_node_ids()  const;

    [[nodiscard]] const PrefixNode* get_node    (int64_t id) const;
    [[nodiscard]]       PrefixNode* get_node_mut(int64_t id);

    [[nodiscard]] int32_t total_cached_pages()  const;
    [[nodiscard]] int64_t total_cached_tokens() const;
    [[nodiscard]] int32_t tokens_per_page()     const { return tokens_per_page_; }

private:
    int32_t tokens_per_page_;
    int64_t next_id_ = 1;
    std::unordered_map<int64_t, PrefixNode> nodes_;

    int64_t alloc_node_id() { return next_id_++; }
};
