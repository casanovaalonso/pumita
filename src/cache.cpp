#include "cache.hpp"
#include <stdexcept>

namespace moe {
CachePlan Cache::plan(const ExpertIds& ids, uint64_t completed, uint64_t signal) {
    if (signal <= completed) throw std::invalid_argument("signal must exceed completed");
    for (size_t i = 0; i < ids.size(); ++i) {
        if (ids[i] >= 512) throw std::invalid_argument("expert id out of range");
        for (size_t j = 0; j < i; ++j)
            if (ids[i] == ids[j]) throw std::invalid_argument("duplicate expert id");
    }
    auto next = entries_;
    CachePlan result{};
    std::array<bool, 10> used{};
    for (size_t i = 0; i < ids.size(); ++i) {
        for (size_t s = 0; s < next.size(); ++s) {
            if (next[s].valid && next[s].id == ids[i]) {
                if (next[s].lastUse > completed) throw std::runtime_error("slot still in use");
                result.slots[i] = static_cast<uint32_t>(s);
                used[s] = true;
                ++result.hits;
                break;
            }
        }
    }
    for (size_t i = 0; i < ids.size(); ++i) {
        bool hit = false;
        for (const auto& entry : entries_) if (entry.valid && entry.id == ids[i]) hit = true;
        if (hit) continue;
        size_t s = 0;
        while (s < next.size() && (used[s] || next[s].lastUse > completed)) ++s;
        if (s == next.size()) throw std::runtime_error("no completed slot available");
        used[s] = true;
        result.slots[i] = static_cast<uint32_t>(s);
        result.misses.push_back(static_cast<uint32_t>(i));
        next[s].valid = true;
        next[s].id = ids[i];
    }
    for (auto s : result.slots) next[s].lastUse = signal;
    entries_ = next;
    return result;
}
void Cache::retain(uint32_t hits, uint64_t completed) {
    if (hits > entries_.size()) throw std::invalid_argument("too many hits");
    for (size_t i = hits; i < entries_.size(); ++i)
        if (entries_[i].lastUse > completed) throw std::runtime_error("slot still in use");
    for (size_t i = hits; i < entries_.size(); ++i) entries_[i].valid = false;
}
}
