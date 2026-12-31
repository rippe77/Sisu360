// Footer-v3 and sibling conventions adapted from reframe360.
#include "legacy.hpp"
#include "detail.hpp"
#include <algorithm>
#include <array>
#include <fstream>

namespace sisu360::legacy {
namespace fs = std::filesystem;

std::vector<std::uint8_t> header(std::istream& in, std::streamoff end, std::uint32_t total,
                                 std::uint32_t footer_version) {
    // The final six-byte descriptor is included in the common 78-byte footer read.
    // Walk the entire chain before accepting metadata, even if it is found first.
    require(footer_version == 3 && total >= 78 && total <= end, "invalid legacy footer");
    const auto first = end - total;
    auto cursor = end - 72;
    std::streamoff metadata = 0;
    std::uint32_t length = 0;
    for (unsigned count = 0; cursor > first; ++count) {
        require(count < 4096 && cursor - first >= 6, "invalid legacy descriptor chain");
        cursor -= 6;
        std::array<std::uint8_t, 6> d;
        in.seekg(cursor);
        require(bool(in.read(reinterpret_cast<char*>(d.data()), 6)), "short legacy descriptor");
        const auto size = std::uint32_t(d[2]) | (std::uint32_t(d[3]) << 8) |
                          (std::uint32_t(d[4]) << 16) | (std::uint32_t(d[5]) << 24);
        require(d[1] && size <= cursor - first, "invalid legacy record bounds");
        cursor -= size;
        if (d[1] == 1) {
            require(d[0] == 1 && !length && size && size <= 1048576,
                    "invalid or duplicate legacy metadata");
            metadata = cursor;
            length = size;
        }
    }
    require(length > 0, "missing legacy metadata");
    std::vector<std::uint8_t> data(length);
    in.seekg(metadata);
    require(bool(in.read(reinterpret_cast<char*>(data.data()), length)), "short legacy metadata");
    return data;
}

namespace {
void require_file(const fs::path& path) {
    std::error_code ec;
    require(fs::is_regular_file(fs::symlink_status(path, ec)) && !ec, "missing legacy component");
}

void distinct(const fs::path& primary, const fs::path& sibling) {
    require_file(sibling);
    std::error_code ec;
    require(!fs::equivalent(primary, sibling, ec) && !ec, "ambiguous legacy component");
}
} // namespace

void primary_name(const fs::path& path) {
    require_file(path);
    const auto name = path.filename().u8string();
    const auto digits = [&](size_t offset, size_t count) {
        const auto text = std::u8string_view(name).substr(offset, count);
        return std::all_of(text.begin(), text.end(),
                           [](char8_t c) { return c >= u8'0' && c <= u8'9'; });
    };
    require(name.size() == 31 && name.starts_with(u8"VID_") && digits(4, 8) && name[12] == u8'_' &&
                digits(13, 6) && name.substr(19, 4) == u8"_00_" && digits(23, 3) &&
                name.ends_with(u8".insv"),
            "expected original legacy VID _00_ name");
}

fs::path secondary(const fs::path& primary) {
    primary_name(primary);
    auto name = primary.filename().u8string();
    name.replace(20, 2, u8"10");
    const auto sibling = primary.parent_path() / name;
    distinct(primary, sibling);
    // The second X3 lens is a plain MP4. Another trailer indicates a separate capture.
    std::ifstream in(sibling, std::ios::binary);
    std::array<char, insta_magic.size()> magic;
    in.seekg(-std::streamoff(magic.size()), std::ios::end);
    require(bool(in.read(magic.data(), magic.size())) &&
                std::string_view(magic.data(), magic.size()) != insta_magic,
            "invalid legacy secondary lens");
    return sibling;
}

void check_proxy_name(const fs::path& primary, const fs::path& proxy, bool split) {
    primary_name(primary);
    auto name = primary.filename().u8string();
    name.replace(0, 3, u8"LRV").replace(20, 2, split ? u8"11" : u8"01").replace(26, 5, u8".lrv");
    distinct(primary, proxy);
    std::error_code ec;
    const auto folder = [](const fs::path& p) {
        return p.has_parent_path() ? p.parent_path() : fs::path(".");
    };
    require(proxy.filename() == fs::path(name) &&
                fs::equivalent(folder(primary), folder(proxy), ec) && !ec,
            "legacy proxy name mismatch");
}
} // namespace sisu360::legacy
