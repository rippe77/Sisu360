#pragma once
#include "reference_orientation.hpp"
#include <variant>

namespace sisu360 {
// Build one immutable trajectory from the same validated sensor records.
using OrientationSolver = std::variant<OrientationTrack, ReferenceOrientation>;
} // namespace sisu360
