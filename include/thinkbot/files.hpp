#pragma once
#include <cstdint>
#include <functional>
#include <string>

namespace thinkbot {
// Inspect a relative path at a byte offset (or entry offset for a directory).
using FileReader = std::function<std::string(const std::string&, std::int64_t)>;
}
