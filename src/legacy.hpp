#pragma once
#include <cstdint>
#include <filesystem>
#include <iosfwd>
#include <string_view>
#include <vector>

namespace sisu360 {
inline constexpr std::string_view insta_magic = "8db42d694ccc418790edff439fe026bf";

namespace legacy {
std::vector<std::uint8_t> header(std::istream&, std::streamoff end, std::uint32_t total,
                                 std::uint32_t footer_version);
void primary_name(const std::filesystem::path&);
std::filesystem::path secondary(const std::filesystem::path&);
void check_proxy_name(const std::filesystem::path& primary, const std::filesystem::path& proxy,
                      bool split);
} // namespace legacy
} // namespace sisu360
