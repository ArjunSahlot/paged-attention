#pragma once

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace test {

inline void expect(bool condition, const char *message) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        std::exit(EXIT_FAILURE);
    }
}

inline bool expect_close(const char *name, const std::vector<float> &actual, const std::vector<float> &expected) {
    constexpr float tolerance = 1e-5f;
    if (actual.size() != expected.size()) {
        std::fprintf(stderr, "FAIL %s: got %zu elements, expected %zu\n", name, actual.size(), expected.size());
        return false;
    }

    for (std::size_t element = 0; element < expected.size(); ++element) {
        if (!(std::fabs(actual[element] - expected[element]) <= tolerance)) {
            std::fprintf(stderr, "FAIL %s: element %zu got %g, expected %g\n",
                         name, element, actual[element], expected[element]);
            return false;
        }
    }

    std::printf("ok   %s\n", name);
    return true;
}

} // namespace test
