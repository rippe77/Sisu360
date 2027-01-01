#include "seam.hpp"
#include "seam_samples.cuh"
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
using namespace sisu360;
using namespace sisu360::seam;

void check(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}

void close(double actual, double expected, double tolerance = 1e-6) {
    if (!(std::abs(actual - expected) <= tolerance)) {
        std::cerr << "expected " << expected << ", got " << actual << '\n';
        throw std::runtime_error("incorrect seam result");
    }
}

std::vector<Pair> strip(int shift, bool texture = true) {
    // Both lenses see the same deterministic, non-periodic rows. The back
    // observes the pattern 'shift' samples later, with an independent offset.
    std::vector<Pair> samples(count);
    for (int c = 0; c < steps * columns; ++c) {
        const auto level = [&](int row) {
            double x = row * 1.313 + c * 3.125;
            return texture ? 30000 + int(12000 * std::sin(x + .13 * row * row)) : 30000;
        };
        for (int row = 0; row < rows; ++row) {
            const auto a = static_cast<uint16_t>(level(row));
            const auto b = static_cast<uint16_t>(level(row - shift) - 1024);
            samples[c * rows + row] = {{a, 32768, 32768}, {b, 33024, 32256}};
        }
    }
    return samples;
}

void matching() {
    for (int shift : {-3, -1, 0, 7, 36}) {
        const auto samples = strip(shift);
        const auto measured = compare(samples, nullptr, 30.);
        for (const auto& bin : measured) {
            check(bin.choice == shift + 3, "incorrect disparity");
            close(bin.apart, shift * .0024, .00035);
            close(bin.colour.x, 1024);
            close(bin.colour.y, -256);
            close(bin.colour.z, 512);
        }
    }
}

void weak_texture() {
    auto samples = strip(0, false);
    close(mismatch(samples, 0, 3), 1.);
    close(mismatch(samples, 0, 0), 1.012);
    for (auto& sample : samples)
        sample.front.y = 33984;
    for (int i = 0; i < columns * rows; ++i)
        samples[i].front.cb += 1600;
    const auto first = compare(samples, nullptr, 30.);
    for (const auto& bin : first) {
        check(bin.choice == 3, "textureless surface must prefer distance");
        close(bin.apart, 0);
    }
    // The triangular seven-bin filter must straddle the zero-angle boundary.
    for (int i = -4; i <= 4; ++i)
        close(first[(steps + i) % steps].colour.y, -256 + 100 * (4 - std::abs(i)));
    const auto next = compare(strip(0, false), &first, 30.);
    close(next[0].colour.y, 144 - 400. / 7.5, 1e-4);
    close(first[0].colour.y, 144);
}

void correlation() {
    auto samples = strip(0, false);
    for (int c = 0; c < columns; ++c) {
        const int sign = (c % 2) ? -1 : 1;
        for (int r = 0; r < rows; ++r) {
            auto& pair = samples[c * rows + r];
            pair.front.y = static_cast<uint16_t>(32768 + sign * 250);
            pair.back.y = static_cast<uint16_t>(33792 + sign * 250);
        }
    }
    // Variance equals the softening constant in both channels.
    close(mismatch(samples, 0, 3), .5, 1e-5);
    for (auto& sample : samples)
        sample.front.y = static_cast<uint16_t>(65536 - sample.front.y);
    close(mismatch(samples, 0, 3), 1);
}

void sample_levels() {
    // Independent sum and first moment of the FFmpeg 9.1 full-range
    // BT.709 ramps after scale=out_range=tv,format=p010le, no resize.
    for (int n : {256, 1024}) {
        for (bool chroma : {false, true}) {
            long long sum = 0, moment = 0;
            for (int i = 0; i < n; ++i) {
                const int code = i * (1024 / n);
                check(limited10(code, false, chroma) == code, "limited input changed");
                const int value = limited10(code, true, chroma);
                sum += value;
                moment += value * i;
            }
            if (n == 256) {
                check(sum == (chroma ? 130745 : 128185), "8-bit levels");
                check(moment == (chroma ? 21567318 : 21132337), "8-bit ramp");
            } else {
                check(sum == (chroma ? 524304 : 514054), "10-bit levels");
                check(moment == (chroma ? 346550629 : 339559617), "10-bit ramp");
            }
        }
    }
    // Nearest chroma uses the pair belonging to the rounded luma location.
    // Include a padded plane in both planar and interleaved 10-bit storage.
    std::uint16_t luma[32]{}, uv[16]{}, cb[8]{}, cr[8]{};
    luma[3 * 8 + 5] = 721;
    cb[4 + 2] = 501;
    cr[4 + 2] = 866;
    Surface s{};
    s.depth = 10;
    s.planes[0] = reinterpret_cast<const unsigned char*>(luma);
    s.planes[1] = reinterpret_cast<const unsigned char*>(cb);
    s.planes[2] = reinterpret_cast<const unsigned char*>(cr);
    s.pitch[0] = 16;
    s.pitch[1] = s.pitch[2] = 8;
    const auto planar = nearest(s, 5, 3);
    check(planar.y == 721 * 64 && planar.cb == 501 * 64 && planar.cr == 866 * 64, "planar");
    s.packed = true;
    luma[3 * 8 + 5] *= 64;
    uv[8 + 4] = 501 * 64;
    uv[8 + 5] = 866 * 64;
    s.planes[1] = reinterpret_cast<const unsigned char*>(uv);
    s.planes[2] = nullptr;
    s.pitch[1] = 16;
    const auto packed = nearest(s, 5, 3);
    check(packed.y == planar.y && packed.cb == planar.cb && packed.cr == planar.cr, "P010");
}

void path() {
    Costs costs{};
    for (auto& column : costs) {
        column.fill(1);
        column[19] = column[20] = 0;
    }
    for (auto choice : smoothest(costs))
        check(choice == 19, "tie must keep first predecessor");
    for (int i = 0; i < steps; ++i) {
        auto& column = costs[i];
        column[20] = 1;
        column[2] = .11f;
        if (i < 3 || i >= steps - 3) {
            column[2] = 0;
            column[19] = .16f;
        }
    }
    auto circle = smoothest(costs);
    for (int i = 0; i < steps; ++i)
        check(circle[i] == (i < 3 || i >= steps - 3 ? 2 : 19), "broken circular path");
    // An isolated weak disagreement should not overcome two transition costs.
    costs[30][19] = .33f;
    costs[30][2] = 0;
    check(smoothest(costs)[30] == 19, "isolated outlier");

    auto& curve = costs[0];
    curve[4] = .375f;
    curve[5] = 0;
    curve[6] = .125f;
    close(refined(curve, 5), 5.25);
    close(refined(curve, 0), 0);
    close(refined(curve, 39), 39);
    curve[4] = 0;
    curve[5] = .2f;
    curve[6] = .5f;
    close(refined(curve, 5), 4.5);
    curve[6] = .1f;
    close(refined(curve, 5), 5);
}

void history() {
    const auto first = compare(strip(36), nullptr, 24.);
    const auto second = compare(strip(-3), &first, 24.);
    const auto third = compare(strip(-3), &second, 24.);
    close(first[17].apart, 36 * .0024);
    close(second[17].apart, (36 - 39. / 6) * .0024);
    close(third[17].apart, (36 - 39. / 6 - 32.5 / 6) * .0024);
    close(compare(strip(-3), &first, 1.)[17].apart, -3 * .0024);
    try {
        compare({}, nullptr, 30.);
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("accepted a truncated sample strip");
}

struct SeamVector {
    int frame, step, choice;
    double apart;
    Vec64 colour;
};

constexpr SeamVector seam_vectors[] = {
#include "reference/seam_vectors.inc"
};
static_assert(std::size(seam_vectors) == 2 * steps);

void fork_vectors() {
    constexpr int shifts[][4] = {{2, 7, 13, 4}, {8, 2, 4, 10}};
    Result previous{};
    std::vector<Pair> samples(count);
    for (int frame = 0; frame < 2; ++frame) {
        for (int column = 0; column < steps * columns; ++column) {
            for (int row = 0; row < rows; ++row) {
                const auto lens_levels = [&](int lens) {
                    const int r = row + 16 - lens * shifts[frame][column / (steps * columns / 4)];
                    const int pattern = (37 * r + 191 * column + 13 * r * r +
                                         11 * (r * column % 75)) % 576;
                    const int y = 202 + pattern + lens * (24 - 17 * frame);
                    const int cb = 460 + column / 2 % 17 + row / 2 % 5 + lens * (11 - 3 * frame);
                    const int cr = 520 - column / 2 % 13 + row / 2 % 7 - lens * (9 + 2 * frame);
                    return Levels{uint16_t(y * 64), uint16_t(cb * 64), uint16_t(cr * 64)};
                };
                samples[column * rows + row] = {lens_levels(0), lens_levels(1)};
            }
        }
        previous = compare(samples, frame == 0 ? nullptr : &previous, 24.);
        for (const auto& test : seam_vectors) {
            if (test.frame != frame)
                continue;
            const auto& bin = previous.at(test.step);
            if (bin.choice != test.choice) {
                std::cerr << "frame " << frame << ", step " << test.step << ", expected choice "
                          << test.choice << ", got " << bin.choice << '\n';
                throw std::runtime_error("fork seam selection differs");
            }
            close(bin.apart, test.apart, 1e-8);
            close(bin.colour.x, test.colour.x, .002);
            close(bin.colour.y, test.colour.y, .002);
            close(bin.colour.z, test.colour.z, .002);
        }
    }
}
} // namespace

int main() try {
    matching();
    weak_texture();
    correlation();
    sample_levels();
    path();
    history();
    fork_vectors();
    std::cout << "synthetic seam matching passed\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
