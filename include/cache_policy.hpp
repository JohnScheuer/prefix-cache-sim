#pragma once
#include <string>
#include <vector>
#include "prefix_tree.hpp"

class PageAllocator;

class IEvictionPolicy {
public:
    virtual ~IEvictionPolicy() = default;
    virtual int32_t evict(RadixTree& tree, PageAllocator& alloc, int32_t pages_needed) = 0;
    [[nodiscard]] virtual std::string name() const = 0;
};

// ── LRU ──────────────────────────────────────────────────
class LRUEviction : public IEvictionPolicy {
public:
    int32_t evict(RadixTree& tree, PageAllocator& alloc, int32_t pages_needed) override {
        int32_t freed = 0;
        while (freed < pages_needed) {
            auto leaves = tree.leaf_node_ids();
            if (leaves.empty()) break;
            int64_t victim = leaves[0];
            int64_t min_t  = tree.get_node(victim)->last_access;
            for (int64_t id : leaves) {
                int64_t t = tree.get_node(id)->last_access;
                if (t < min_t) { min_t = t; victim = id; }
            }
            int32_t f = tree.evict_node(victim, alloc);
            if (f == 0) break;
            freed += f;
        }
        return freed;
    }
    [[nodiscard]] std::string name() const override { return "LRU"; }
};

// ── LFU ──────────────────────────────────────────────────
class LFUEviction : public IEvictionPolicy {
public:
    int32_t evict(RadixTree& tree, PageAllocator& alloc, int32_t pages_needed) override {
        int32_t freed = 0;
        while (freed < pages_needed) {
            auto leaves = tree.leaf_node_ids();
            if (leaves.empty()) break;
            int64_t victim = leaves[0];
            const PrefixNode* best = tree.get_node(victim);
            for (int64_t id : leaves) {
                const PrefixNode* n = tree.get_node(id);
                if (n->access_count < best->access_count ||
                    (n->access_count == best->access_count &&
                     n->last_access  < best->last_access))
                { best = n; victim = id; }
            }
            int32_t f = tree.evict_node(victim, alloc);
            if (f == 0) break;
            freed += f;
        }
        return freed;
    }
    [[nodiscard]] std::string name() const override { return "LFU"; }
};

// ── FIFO ─────────────────────────────────────────────────
class FIFOEviction : public IEvictionPolicy {
public:
    int32_t evict(RadixTree& tree, PageAllocator& alloc, int32_t pages_needed) override {
        int32_t freed = 0;
        while (freed < pages_needed) {
            auto leaves = tree.leaf_node_ids();
            if (leaves.empty()) break;
            int64_t victim = leaves[0];
            int64_t min_t  = tree.get_node(victim)->insert_tick;
            for (int64_t id : leaves) {
                int64_t t = tree.get_node(id)->insert_tick;
                if (t < min_t) { min_t = t; victim = id; }
            }
            int32_t f = tree.evict_node(victim, alloc);
            if (f == 0) break;
            freed += f;
        }
        return freed;
    }
    [[nodiscard]] std::string name() const override { return "FIFO"; }
};

// ── SizeLRU ──────────────────────────────────────────────
class SizeLRUEviction : public IEvictionPolicy {
public:
    explicit SizeLRUEviction(double alpha = 100.0) : alpha_(alpha) {}

    int32_t evict(RadixTree& tree, PageAllocator& alloc, int32_t pages_needed) override {
        int32_t freed = 0;
        while (freed < pages_needed) {
            auto leaves = tree.leaf_node_ids();
            if (leaves.empty()) break;
            int64_t victim    = leaves[0];
            double  min_score = score(tree.get_node(victim));
            for (int64_t id : leaves) {
                double s = score(tree.get_node(id));
                if (s < min_score) { min_score = s; victim = id; }
            }
            int32_t f = tree.evict_node(victim, alloc);
            if (f == 0) break;
            freed += f;
        }
        return freed;
    }
    [[nodiscard]] std::string name() const override { return "SizeLRU"; }

private:
    double alpha_;
    [[nodiscard]] double score(const PrefixNode* n) const {
        if (!n) return 0.0;
        return static_cast<double>(n->last_access)
             + alpha_ * static_cast<double>(n->page_count());
    }
};
