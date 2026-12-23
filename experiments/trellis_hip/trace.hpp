#pragma once
#include "common.hpp"

#ifdef TRELLIS_PROFILE
#include <vector>

namespace trace {
struct Events {
    std::vector<hipEvent_t> events;
    std::vector<int> tags;
    bool active=false;
    ~Events() { for (auto e:events) (void)hipEventDestroy(e); }
    void start(int capacity) {
        active=false;
        tags.clear();
        events.reserve(capacity);
        tags.reserve(capacity);
        while (events.size()<size_t(capacity)) {
            hipEvent_t e{};
            HIP_CHECK(hipEventCreate(&e));
            events.push_back(e);
        }
        active=true;
    }
    void mark(int tag,hipStream_t stream) {
        if (!active) return;
        if (tags.size()==events.size()) throw std::runtime_error("Trace capacity exceeded");
        HIP_CHECK(hipEventRecord(events[tags.size()],stream));
        tags.push_back(tag);
    }
};
inline thread_local Events timer;
}
#define MARK(tag) trace::timer.mark(tag,stream)
#else
#define MARK(tag) ((void)0)
#endif
