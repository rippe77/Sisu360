#pragma once
#include "reference_orientation.hpp"
#include <variant>

namespace sisu360 {
// Build one immutable trajectory from the same validated sensor records.
using OrientationSolver = std::variant<OrientationTrack, ReferenceOrientation>;

template <class... Args>
OrientationSolver make_orientation(bool reference, const Args&... args) {
    if (reference)
        return OrientationSolver(std::in_place_type<ReferenceOrientation>, args...);
    return OrientationSolver(std::in_place_type<OrientationTrack>, args...);
}
} // namespace sisu360
