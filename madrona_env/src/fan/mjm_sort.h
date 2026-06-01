// PORTING NOTE (Madrona): the bundled libc++ static archive omits the
// std::__sort<__less<T>, T*> template instantiations for uint8_t / uint16_t,
// so calls to std::sort against these types fail at link time. The ported
// fan_calculator/shanten files only sort small POD arrays (≤14 elements),
// so we replace std::sort with this tiny insertion-sort header to drop the
// libc++ dependency for the affected instantiations.
#pragma once

namespace mahjong {
template <typename It>
inline void mjm_insertion_sort(It first, It last) {
    for (It i = first + 1; i < last; ++i) {
        auto key = *i;
        It j = i;
        while (j > first && *(j - 1) > key) {
            *j = *(j - 1);
            --j;
        }
        *j = key;
    }
}
}  // namespace mahjong
