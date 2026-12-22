// Both ranks are 1-based. The caller zeroes the two output arrays for masked items.
// A Fenwick tree over decreasing novelty stores counts and longest chain lengths.
#include <algorithm>
#include <cstdint>
#include <numeric>
#include <vector>

extern "C" void pareto_ranks(int n, int levels, const double* scores, const int32_t* novelty,
                             const uint8_t* eligible, uint16_t* survival, uint16_t* depth) {
    std::vector<int> order, count(levels + 1), longest(levels + 1);
    order.reserve(n);
    for (int i = 0; i < n; ++i)
        if (eligible[i]) order.push_back(i);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        return scores[a] == scores[b] ? novelty[a] < novelty[b] : scores[a] > scores[b];
    });
    for (int start = 0; start < static_cast<int>(order.size());) {
        const int i = order[start];
        int end = start + 1;
        // Tied pairs do not dominate each other. Insert the group only after querying it.
        while (end < static_cast<int>(order.size()) && scores[order[end]] == scores[i]
               && novelty[order[end]] == novelty[i]) ++end;
        int d = 0, parent = 0;
        for (int z = novelty[i]; z > 0; z -= z & -z) {
            d += count[z];
            parent = std::max(parent, longest[z]);
        }
        for (int k = start; k < end; ++k) {
            survival[order[k]] = 1 + d;
            depth[order[k]] = 1 + parent;
        }
        for (int z = novelty[i]; z <= levels; z += z & -z) {
            count[z] += end - start;
            longest[z] = std::max(longest[z], 1 + parent);
        }
        start = end;
    }
}
