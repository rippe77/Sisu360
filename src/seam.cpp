// Adapted from reframe360 seam.blood (fork 9695556). See THIRD_PARTY_NOTICES.md.
#include "seam.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace sisu360::seam {
namespace {
constexpr int fewest = -3, reach = 14, window = 2 * reach + 1;
constexpr float samples = columns * window;
static_assert(rows / 2 + reach + (fewest + choices) / 2 < rows);

template <typename Add> void each_pair(std::span<const Pair> strip, int step, int choice, Add add) {
    const int apart = choice + fewest;
    // Floor division also for negative, odd disparities.
    const int front = rows / 2 - reach - int(std::floor(.5 * apart));
    for (int c = 0; c < columns; ++c) {
        const int start = (step * columns + c) * rows + front;
        for (int r = start; r < start + window; ++r)
            add(strip[r].front, strip[r + apart].back);
    }
}

Vec colour_difference(std::span<const Pair> strip, int step, int choice) {
    Vec sum{};
    each_pair(strip, step, choice, [&](Levels a, Levels b) {
        sum = sum + Vec{float(a.y), float(a.cb), float(a.cr)} -
              Vec{float(b.y), float(b.cb), float(b.cr)};
    });
    return sum * (1.f / samples);
}
} // namespace

float mismatch(std::span<const Pair> strip, int step, int choice) {
    if (strip.size() != count || step < 0 || step >= steps || choice < 0 || choice >= choices)
        throw std::invalid_argument("invalid seam sample window");
    float a = 0, b = 0, aa = 0, bb = 0, ab = 0;
    each_pair(strip, step, choice, [&](Levels front, Levels back) {
        const float x = front.y - 32768.f, y = back.y - 32768.f;
        a += x;
        b += y;
        aa += x * x;
        bb += y * y;
        ab += x * y;
    });
    a /= samples;
    b /= samples;
    constexpr float faint = 250.f * 250.f;
    const float va = aa / samples - a * a;
    const float vb = bb / samples - b * b;
    const float similarity = (ab / samples - a * b) / std::sqrt((va + faint) * (vb + faint));
    return 1.f - std::max(similarity, 0.f) + .004f * std::abs(choice + fewest);
}

Path smoothest(const Costs& costs) {
    // Two laps. Keep the middle lap during the backward pass to avoid a cut
    // at the arbitrary zero azimuth. Strict comparison preserves tie order.
    std::array<float, choices> totals{}, next;
    std::array<std::array<std::uint8_t, choices>, 2 * steps> from;
    for (int i = 0; i < 2 * steps; ++i) {
        for (int c = 0; c < choices; ++c) {
            float least = 1e30f;
            int best = 0;
            for (int p = 0; p < choices; ++p) {
                const float jump = std::min(.05f * std::abs(c - p), .35f);
                const float total = totals[p] + jump;
                if (total < least) {
                    least = total;
                    best = p;
                }
            }
            from[i][c] = static_cast<std::uint8_t>(best);
            next[c] = least + costs[i % steps][c];
        }
        totals = next;
    }
    int c = int(std::min_element(totals.begin(), totals.end()) - totals.begin());
    Path path{};
    for (int i = 2 * steps - 1; i >= steps / 2; --i) {
        if (i < steps + steps / 2)
            path[i % steps] = c;
        c = from[i][c];
    }
    return path;
}

double refined(const std::array<float, choices>& curve, int choice) {
    if (choice < 0 || choice >= choices)
        throw std::invalid_argument("invalid seam choice");
    if (choice == 0 || choice + 1 == choices)
        return choice;
    const float a = curve[choice - 1], b = curve[choice], c = curve[choice + 1];
    const float bend = a - 2 * b + c;
    if (bend <= 1e-6f)
        return choice;
    return choice + double(std::clamp(.5f * (a - c) / bend, -.5f, .5f));
}

Result compare(std::span<const Pair> strip, const Result* previous, double settle_frames) {
    if (strip.size() != count || !(settle_frames > 0) || !std::isfinite(settle_frames))
        throw std::invalid_argument("invalid seam input");
    Costs costs;
    for (int i = 0; i < steps; ++i)
        for (int c = 0; c < choices; ++c)
            costs[i][c] = mismatch(strip, i, c);
    const auto path = smoothest(costs);
    std::array<Vec, steps> colours;
    for (int i = 0; i < steps; ++i)
        colours[i] = colour_difference(strip, i, path[i]);

    Result result;
    const double share = 1. / std::max(1., settle_frames);
    for (int i = 0; i < steps; ++i) {
        auto& bin = result[i];
        bin.choice = path[i];
        bin.apart = (refined(costs[i], path[i]) + fewest) * row_height;
        bin.colour = {};
        for (int j = -3; j <= 3; ++j) {
            const float weight = (4 - std::abs(j)) / 16.f;
            bin.colour = bin.colour + colours[(i + steps + j) % steps] * weight;
        }
        if (previous) {
            const auto& old = (*previous)[i];
            bin.apart = old.apart + (bin.apart - old.apart) * share;
            bin.colour = old.colour + (bin.colour - old.colour) * float(share);
        }
    }
    return result;
}
} // namespace sisu360::seam
