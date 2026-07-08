#pragma once
#include <algorithm>
#include <cstdint>
#include <numeric>
#include <optional>
#include <random>
#include <vector>

class PageAllocator {
public:
    PageAllocator(int32_t total_pages, int32_t page_bytes, uint64_t seed = 42)
        : total_pages_(total_pages),
          page_bytes_(page_bytes),
          owner_(total_pages, -1)
    {
        free_list_.resize(total_pages);
        std::iota(free_list_.begin(), free_list_.end(), 0);
        std::mt19937_64 rng(seed);
        std::shuffle(free_list_.begin(), free_list_.end(), rng);
    }

    [[nodiscard]] std::optional<int32_t> alloc_page(int64_t seq_id, int32_t /*logical*/) {
        if (free_list_.empty()) return std::nullopt;
        int32_t p = free_list_.back();
        free_list_.pop_back();
        owner_[p] = seq_id;
        return p;
    }

    void free_page(int32_t phys) {
        owner_[phys] = -1;
        free_list_.push_back(phys);
    }

    [[nodiscard]] int64_t external_fragmentation_bytes() const {
        std::vector<bool> is_free(total_pages_, false);
        for (int32_t p : free_list_) is_free[p] = true;
        int32_t max_run = 0, run = 0;
        for (int32_t i = 0; i < total_pages_; ++i) {
            if (is_free[i]) { ++run; max_run = std::max(max_run, run); }
            else { run = 0; }
        }
        int32_t fragmented = static_cast<int32_t>(free_list_.size()) - max_run;
        return static_cast<int64_t>(fragmented) * page_bytes_;
    }

    [[nodiscard]] int32_t free_pages()  const { return static_cast<int32_t>(free_list_.size()); }
    [[nodiscard]] int32_t total_pages() const { return total_pages_; }
    [[nodiscard]] int32_t page_bytes()  const { return page_bytes_; }

private:
    int32_t              total_pages_;
    int32_t              page_bytes_;
    std::vector<int32_t> free_list_;
    std::vector<int64_t> owner_;
};
