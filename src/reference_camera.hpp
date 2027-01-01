#pragma once
#include "math.hpp"
#include "sisu360/sisu360.hpp"

namespace sisu360::reference {
double focal(const View&);
Vec64 direction(const View&, double x, double y);
} // namespace sisu360::reference
