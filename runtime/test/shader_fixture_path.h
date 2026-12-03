// Synthetic GPU test shaders are packaged under generated/ in runtime-windows artifacts.
// Run downloaded tests from the artifact directory, as CTest does for a local build.
#pragma once

#include <filesystem>
#include <string>
#include <string_view>

namespace vktest {
namespace detail {
inline std::filesystem::path find_shader_fixture(const std::filesystem::path& compiled_path,
                                                std::filesystem::file_type type) {
    if (std::filesystem::status(compiled_path).type() == type) return compiled_path;
    const auto packaged = std::filesystem::path("generated") / compiled_path.filename();
    if (std::filesystem::status(packaged).type() == type) return packaged;
    // Preserve the original path in the caller's missing-file diagnostic.
    return compiled_path;
}

// The narrow paths supplied by CMake's fixture definitions are UTF-8.
inline std::filesystem::path fixture_path_from_utf8(std::string_view bytes) {
    return std::filesystem::path(std::u8string(bytes.begin(), bytes.end()));
}
}  // namespace detail

inline std::filesystem::path shader_fixture_path(const std::filesystem::path& compiled_path) {
    return detail::find_shader_fixture(compiled_path, std::filesystem::file_type::regular);
}

inline std::filesystem::path shader_fixture_path(const char* compiled_utf8) {
    return shader_fixture_path(detail::fixture_path_from_utf8(compiled_utf8));
}

inline std::filesystem::path shader_fixture_directory(const char* compiled_utf8) {
    return detail::find_shader_fixture(detail::fixture_path_from_utf8(compiled_utf8),
                                       std::filesystem::file_type::directory);
}
}  // namespace vktest
