// Compare unprojected P010 samples against an isolated fork diagnostic.
#include "reference_grade.cuh"
#include "reference_sampling.cuh"
#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

using namespace sisu360;
#ifdef SISU360_CUDA
void grade_on_device(const reference::GradePoint* table, Vec* samples, int count);
#endif

namespace {
static_assert(std::endian::native == std::endian::little);
static_assert(sizeof(Vec) == 12 && sizeof(seam::Levels) == 6);

template <class T> std::vector<T> load(const char* path, std::streamoff limit) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    const std::streamoff size = input.tellg();
    if (size <= 0 || size > limit || size % sizeof(T))
        throw std::runtime_error("missing or malformed grade data");
    std::vector<T> result(static_cast<std::size_t>(size) / sizeof(T));
    if (!input.seekg(0).read(reinterpret_cast<char*>(result.data()), size))
        throw std::runtime_error("short grade data");
    return result;
}

void verify(const std::vector<Vec>& bgr, const std::vector<Vec>& expected) {
    for (std::size_t i = 0; i < expected.size(); ++i) {
        const Vec rgb{bgr[i].z, bgr[i].y, bgr[i].x};
        using Channels = std::array<std::uint32_t, 3>;
        if (std::bit_cast<Channels>(rgb) != std::bit_cast<Channels>(expected[i]))
            throw std::runtime_error("graded RGB float mismatch at sample " + std::to_string(i));
    }
}

int compare(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "cube") {
        // Decimal output round-trips the binary32 entries without depending
        // on the operating system's stdout text mode or struct padding.
        const auto table = reference::ilog_table();
        std::cout << std::setprecision(std::numeric_limits<float>::max_digits10);
        for (int i = 0; i < reference::grade_count; ++i) {
            const auto [b, g, r] = table[i].bgr;
            std::cout << r << ' ' << g << ' ' << b << '\n';
        }
        return std::cout.flush() ? 0 : 1;
    }
    constexpr std::streamoff limit = 4 << 20;
    const std::string_view mode = argc == 3 ? argv[1] : "";
    const std::string_view range = argc == 3 ? argv[2] : "";
    if (range != "tv" && range != "pc")
        throw std::runtime_error("expected tv or pc input range");
    if (mode == "range") {
        // Expose the production mapping for full-plane tests without creating a grade.
        for (const bool chroma : {false, true}) {
            for (int code = 0; code < 1024; ++code)
                std::cout << limited10(code, range == "pc", chroma) << ' ';
            std::cout << '\n';
        }
        return 0;
    }
    const auto raw = load<seam::Levels>("input.p010", limit);
    const auto codes = load<seam::Levels>("samples.p010", limit);
    const auto expected = load<Vec>("graded.f32", 2 * limit);
    if (expected.size() != codes.size() || raw.size() != codes.size())
        throw std::runtime_error("grade sample count mismatch");
    std::vector<Vec> values;
    values.reserve(codes.size());
    const auto normalize = [full = range == "pc"](std::uint16_t value, bool chroma) {
        if (value & 63)
            throw std::runtime_error("expected left-aligned P010 codes");
        return limited10(value >> 6, full, chroma) * 64;
    };
    for (std::size_t i = 0; i < raw.size(); ++i) {
        const auto& input = raw[i];
        const int y = normalize(input.y, false);
        const int cb = normalize(input.cb, true);
        const int cr = normalize(input.cr, true);
        if (y != codes[i].y || cb != codes[i].cb || cr != codes[i].cr)
            throw std::runtime_error("range mismatch at sample " + std::to_string(i));
        values.push_back({float(y), float(cb), float(cr)});
    }
    const auto table = reference::ilog_table();
    if (mode == "cpu") {
        for (auto& sample : values)
            sample = reference::grade_bgr(table.get(), reference::to_bgr(sample));
#ifdef SISU360_CUDA
    } else if (mode == "cuda") {
        grade_on_device(table.get(), values.data(), static_cast<int>(values.size()));
#endif
    } else {
        throw std::runtime_error("expected cpu or a compiled cuda backend");
    }
    verify(values, expected);
    std::cout << mode << " " << values.size() << " exact\n";
    return 0;
}
} // namespace

int main(int argc, char** argv) {
    try {
        return compare(argc, argv);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    } catch (...) {
        std::fputs("unexpected grade diagnostic failure\n", stderr);
        return 1;
    }
}
