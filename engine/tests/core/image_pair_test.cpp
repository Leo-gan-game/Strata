#include "strata/core/image_pair.hpp"
#include <cassert>
#include <cstdio>

int main(int argc, char** argv) {
    if (argc != 2) return 2; // path in the test runner's private temporary directory
    using Pair = strata::core::ImagePairRows;
    const std::vector<int64_t> ids = {7, 42, 42, 8, 42, 9};
    const std::vector<Pair::Grid> grid = {{2, 1, 2}, {1, 1, 1}};
    const std::vector<float> payload = {1, 2, 3, 4, 5, 6};
    auto put = [&](int count) {
        std::ofstream out(argv[1], std::ios::binary);
        size_t start = 0;
        for (auto g : grid) {
            int32_t h[] = {0x31455653, g[0], g[1], g[2], 2};
            out.write(reinterpret_cast<char*>(h), sizeof h);
            const int n = start ? count : 4;
            out.write(reinterpret_cast<const char*>(payload.data() + start), n * sizeof(float));
            start += n;
        }
    };
    put(2);
    Pair a;
    assert(a.load(argv[1], grid, ids, 42, 2));
    assert(!a.rows[0] && !a.rows[3] && !a.rows[5]);
    assert(a.rows[1][0] == 1 && a.rows[2][1] == 4 && a.rows[4][1] == 6);
    assert(a.matches(grid, payload));
    auto changed = payload;
    changed[1] = 99;
    assert(!a.matches(grid, changed));
    auto flipped = grid;
    flipped[0] = {2, 2, 1};
    assert(!a.matches(flipped, payload));
    Pair b;
    assert(!b.load(argv[1], flipped, ids, 42, 2));
    assert(!b.load(argv[1], grid, ids, 42, 3));
    assert(!b.load(argv[1], grid, {7,42,8,42,9}, 42, 2));
    assert(!b.load(argv[1], grid, {7,42,42,8,42,42,9}, 42, 2));
    assert(!b.load(argv[1], grid, {7,42,42,8,42}, 42, 2));
    std::ofstream(argv[1], std::ios::binary | std::ios::app).put('x');
    assert(!b.load(argv[1], grid, ids, 42, 2));
    put(1);
    assert(!b.load(argv[1], grid, ids, 42, 2));
    assert(a.matches(grid, payload));
    std::remove(argv[1]);
}
