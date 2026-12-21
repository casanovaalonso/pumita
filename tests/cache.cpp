#ifdef NDEBUG
#undef NDEBUG
#endif
#include "cache.hpp"
#include <algorithm>
#include <cassert>
#include <stdexcept>
using namespace moe;
int main() {
    Cache c;
    ExpertIds a{0,1,2,3,4,5,6,7,8,9}, b{10,11,12,13,14,15,16,17,18,19};
    auto p = c.plan(a, 0, 1); assert(p.hits == 0 && p.misses.size() == 10);
    try { c.plan(b, 0, 2); assert(false); } catch (const std::runtime_error&) {}
    auto reversed = a; std::reverse(reversed.begin(), reversed.end());
    p = c.plan(reversed, 1, 2); assert(p.hits == 10 && p.slots[0] == 9);
    p = c.plan(b, 2, 3); assert(p.hits == 0);
    p = c.plan(a, 3, 4); assert(p.hits == 0);
    c.retain(5, 4);
    p = c.plan(a, 4, 5); assert(p.hits == 5 && p.misses.size() == 5);
    auto invalid = a; invalid[9] = invalid[0];
    try { c.plan(invalid, 5, 6); assert(false); } catch (const std::invalid_argument&) {}
    invalid = a; invalid[9] = 512;
    try { c.plan(invalid, 5, 6); assert(false); } catch (const std::invalid_argument&) {}
    p = c.plan(a, 5, 6); assert(p.hits == 10);
    try { c.retain(0, 5); assert(false); } catch (const std::runtime_error&) {}
    p = c.plan(a, 6, 7); assert(p.hits == 10);
    try { c.plan(a, 6, 8); assert(false); } catch (const std::runtime_error&) {}
    try { c.plan(a, 7, 7); assert(false); } catch (const std::invalid_argument&) {}
    auto mixed = b;
    mixed[8] = a[0];
    mixed[9] = a[1];
    p = c.plan(mixed, 7, 8);
    assert(p.hits == 2 && p.slots[8] == 0 && p.slots[9] == 1 && p.slots[0] == 2);
}
