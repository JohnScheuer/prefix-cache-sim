#include "prefix_tree.hpp"
#include "allocator.hpp"
#include <algorithm>
#include <cmath>

RadixTree::RadixTree(int32_t tokens_per_page)
    : tokens_per_page_(tokens_per_page)
{
    PrefixNode root;
    root.node_id = 0;
    nodes_[0] = std::move(root);
}

PrefixLookupResult RadixTree::lookup(
    const std::vector<int32_t>& prompt_tokens,
    double flops_per_token,
    double gpu_flops) const
{
    PrefixLookupResult result;
    if (prompt_tokens.empty()) return result;

    int64_t cur_id = 0;
    size_t  pos    = 0;
    result.matched_node_ids.push_back(0);

    while (pos < prompt_tokens.size()) {
        const PrefixNode* cur = get_node(cur_id);
        if (!cur) break;

        auto it = cur->children.find(prompt_tokens[pos]);
        if (it == cur->children.end()) break;

        int64_t child_id = it->second;
        const PrefixNode* child = get_node(child_id);
        if (!child || child->evicted) break;

        const auto& seg = child->token_ids;
        size_t match_len = 0;
        while (match_len < seg.size() &&
               pos + match_len < prompt_tokens.size() &&
               seg[match_len] == prompt_tokens[pos + match_len])
        { ++match_len; }

        if (match_len == 0) break;

        int32_t full_pages = static_cast<int32_t>(match_len) / tokens_per_page_;
        full_pages = std::min(full_pages, child->page_count());

        result.matched_tokens += static_cast<int32_t>(match_len);
        result.cached_pages   += full_pages;
        result.matched_node_ids.push_back(child_id);

        pos += match_len;
        if (match_len < seg.size()) break;
        cur_id = child_id;
    }

    int32_t total_prompt = static_cast<int32_t>(prompt_tokens.size());
    result.is_full_hit = (result.matched_tokens >= total_prompt);

    if (gpu_flops > 0.0 && flops_per_token > 0.0) {
        auto cost = [&](int32_t n) {
            return static_cast<double>(n) * static_cast<double>(n)
                   * flops_per_token / gpu_flops;
        };
        result.prefill_saved_s =
            cost(total_prompt) - cost(total_prompt - result.matched_tokens);
    }

    return result;
}

int32_t RadixTree::insert(
    const std::vector<int32_t>& prompt_tokens,
    int64_t tick,
    PageAllocator& alloc,
    int64_t seq_id)
{
    if (prompt_tokens.empty()) return 0;

    int32_t pages_allocated = 0;
    int64_t cur_id = 0;
    size_t  pos    = 0;

    // ── traverse existing path ────────────────────────────
    while (pos < prompt_tokens.size()) {
        PrefixNode* cur = get_node_mut(cur_id);
        if (!cur) break;

        auto it = cur->children.find(prompt_tokens[pos]);
        if (it == cur->children.end()) break;

        int64_t child_id = it->second;
        PrefixNode* child = get_node_mut(child_id);
        if (!child) break;

        if (child->evicted) {
            child->evicted      = false;
            child->last_access  = tick;
            child->access_count = 1;
            child->insert_tick  = tick;
        }

        const auto& seg = child->token_ids;
        size_t match_len = 0;
        while (match_len < seg.size() &&
               pos + match_len < prompt_tokens.size() &&
               seg[match_len] == prompt_tokens[pos + match_len])
        { ++match_len; }

        if (match_len == 0) break;

        if (match_len < seg.size()) {
            // ── split ────────────────────────────────────
            int64_t mid_id = alloc_node_id();
            PrefixNode mid;
            mid.node_id      = mid_id;
            mid.parent_id    = cur_id;
            mid.last_access  = tick;
            mid.access_count = 1;
            mid.insert_tick  = tick;
            mid.token_ids.assign(seg.begin(), seg.begin() + match_len);

            int32_t mid_pages = static_cast<int32_t>(match_len) / tokens_per_page_;
            mid_pages = std::min(mid_pages, child->page_count());
            for (int32_t i = 0; i < mid_pages; ++i)
                mid.kv_table.l2p.push_back(child->kv_table.l2p[i]);

            std::vector<int32_t> rem_tok(seg.begin() + match_len, seg.end());
            std::vector<int32_t> rem_pgs(
                child->kv_table.l2p.begin() + mid_pages,
                child->kv_table.l2p.end());
            child->token_ids    = std::move(rem_tok);
            child->kv_table.l2p = std::move(rem_pgs);
            child->parent_id    = mid_id;

            if (!child->token_ids.empty())
                mid.children[child->token_ids[0]] = child_id;

            cur->children[prompt_tokens[pos]] = mid_id;
            nodes_[mid_id] = std::move(mid);

            pos    += match_len;
            cur_id  = mid_id;
            break;
        }

        child->last_access = tick;
        child->access_count++;
        pos    += match_len;
        cur_id  = child_id;
    }

    // ── insert remaining tokens ───────────────────────────
    while (pos < prompt_tokens.size()) {
        PrefixNode* cur = get_node_mut(cur_id);
        if (!cur) break;

        size_t remaining = prompt_tokens.size() - pos;

        int64_t new_id = alloc_node_id();
        PrefixNode nn;
        nn.node_id      = new_id;
        nn.parent_id    = cur_id;
        nn.last_access  = tick;
        nn.access_count = 1;
        nn.insert_tick  = tick;
        nn.token_ids.assign(prompt_tokens.begin() + pos, prompt_tokens.end());

        int32_t pages_needed =
            (static_cast<int32_t>(remaining) + tokens_per_page_ - 1) / tokens_per_page_;
        for (int32_t i = 0; i < pages_needed; ++i) {
            auto phys = alloc.alloc_page(seq_id, i);
            if (!phys) break;
            nn.kv_table.l2p.push_back(*phys);
            ++pages_allocated;
        }

        cur->children[prompt_tokens[pos]] = new_id;
        nodes_[new_id] = std::move(nn);
        pos += remaining;
        cur_id = new_id;
    }

    return pages_allocated;
}

void RadixTree::touch(const std::vector<int64_t>& node_ids, int64_t tick) {
    for (int64_t id : node_ids) {
        PrefixNode* n = get_node_mut(id);
        if (n) { n->last_access = tick; n->access_count++; }
    }
}

int32_t RadixTree::evict_node(int64_t node_id, PageAllocator& alloc) {
    if (node_id == 0) return 0;
    PrefixNode* node = get_node_mut(node_id);
    if (!node || node->evicted || !node->is_leaf()) return 0;

    int32_t freed = 0;
    for (int32_t phys : node->kv_table.l2p) { alloc.free_page(phys); ++freed; }
    node->kv_table.l2p.clear();
    node->evicted = true;

    PrefixNode* parent = get_node_mut(node->parent_id);
    if (parent && !node->token_ids.empty())
        parent->children.erase(node->token_ids[0]);

    return freed;
}

std::vector<int64_t> RadixTree::leaf_node_ids() const {
    std::vector<int64_t> v;
    for (const auto& [id, node] : nodes_)
        if (id != 0 && !node.evicted && node.is_leaf()) v.push_back(id);
    return v;
}

std::vector<int64_t> RadixTree::all_node_ids() const {
    std::vector<int64_t> v;
    for (const auto& [id, node] : nodes_)
        if (id != 0 && !node.evicted) v.push_back(id);
    return v;
}

const PrefixNode* RadixTree::get_node(int64_t id) const {
    auto it = nodes_.find(id);
    return (it != nodes_.end()) ? &it->second : nullptr;
}

PrefixNode* RadixTree::get_node_mut(int64_t id) {
    auto it = nodes_.find(id);
    return (it != nodes_.end()) ? &it->second : nullptr;
}

int32_t RadixTree::total_cached_pages() const {
    int32_t t = 0;
    for (const auto& [id, node] : nodes_)
        if (!node.evicted) t += node.page_count();
    return t;
}

int64_t RadixTree::total_cached_tokens() const {
    int64_t t = 0;
    for (const auto& [id, node] : nodes_)
        if (id != 0 && !node.evicted) t += node.token_count();
    return t;
}
