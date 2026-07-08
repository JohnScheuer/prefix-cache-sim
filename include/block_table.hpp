#pragma once
#include <cstdint>
#include <vector>

struct BlockTable {
    std::vector<int32_t> l2p;   // logical page → physical page
};
