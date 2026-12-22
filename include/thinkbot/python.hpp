#pragma once
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace thinkbot {
struct PythonTool {
    using Runner = std::function<std::pair<int, std::string>(
        const std::string&, const std::vector<std::string>&, std::function<bool()>)>;
    Runner run;
    std::vector<std::string> packages;
};
} // namespace thinkbot
