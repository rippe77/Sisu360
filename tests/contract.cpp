#include <sisu360/sisu360.hpp>
#include <stdexcept>
int main() {
    try {auto file=sisu360::open("missing-file-for-test.insv");}
    catch (const std::runtime_error&) {return 0;}
    return 1;
}
