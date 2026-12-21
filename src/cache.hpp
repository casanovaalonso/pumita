#pragma once
#include "expert.hpp"

namespace moe {
struct CachePlan {
    ExpertIds slots;
    uint32_t hits;
    std::vector<uint32_t> misses;
};
class Cache {
public:
    CachePlan plan(const ExpertIds& ids, uint64_t completed, uint64_t signal);
    void retain(uint32_t hits, uint64_t completed);
private:
    struct Entry { uint32_t id = 0; uint64_t lastUse = 0; bool valid = false; };
    std::array<Entry, 10> entries_{};
};
}
