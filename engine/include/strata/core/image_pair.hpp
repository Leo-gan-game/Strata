#pragma once
#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <vector>
#include <string>

namespace strata::core {
// Paired admissions share the device position table. Identical token streams and
// identical record shapes imply identical image offsets and (t,h,w) positions.
struct ImagePairRows {
    using Grid = std::array<int32_t, 3>;
    std::vector<Grid> grids;
    std::vector<float> data;
    std::vector<const float*> rows;

    bool load(const std::string& path, const std::vector<Grid>& layout,
              const std::vector<int64_t>& tokens, int64_t pad, int64_t width) {
        if (layout.empty() || width <= 0 || tokens.empty() || tokens.back() == pad) return false;
        std::ifstream in(path, std::ios::binary);
        if (!in) return false;
        size_t count = 0;
        for (auto g : layout) {
            if (g[1] <= 0 || g[2] <= 0 || int64_t(g[1]) * g[2] != g[0] ||
                size_t(g[0]) > tokens.size() - count) return false;
            count += size_t(g[0]);
        }
        if (count > (256u << 20) / sizeof(float) / size_t(width)) return false;
        grids = layout;
        data.resize(count * width);
        rows.assign(tokens.size(), nullptr);
        size_t pos = 0, off = 0;
        for (auto g : grids) {
            int32_t head[5];
            if (!in.read(reinterpret_cast<char*>(head), sizeof(head)) ||
                head[0] != 0x31455653 || head[4] != width ||
                Grid{head[1], head[2], head[3]} != g) return false;
            const size_t len = size_t(g[0]) * width;
            if (!in.read(reinterpret_cast<char*>(data.data() + off), len * sizeof(float))) return false;
            while (pos < tokens.size() && tokens[pos] != pad) ++pos;
            for (int j = 0; j < g[0]; ++j) {
                if (pos >= tokens.size() || tokens[pos] != pad) return false;
                rows[pos++] = data.data() + off;
                off += width;
            }
        }
        for (; pos < tokens.size(); ++pos) if (tokens[pos] == pad) return false;
        return in.peek() == std::char_traits<char>::eof() && !in.bad();
    }

    bool matches(const std::vector<Grid>& layout, const std::vector<float>& actual) const {
        return grids == layout && !data.empty() && data.size() == actual.size() &&
               std::memcmp(data.data(), actual.data(), data.size() * sizeof(float)) == 0;
    }
};
} // namespace strata::core
