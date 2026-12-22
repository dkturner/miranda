#pragma once
#include "thinkbot/robot.hpp"
#include "thinkbot/files.hpp"
#include <atomic>

namespace thinkbot {
struct ModelResult {
    Decision decision;
    std::string summary;
    std::string code;
    std::vector<std::string> packages;
    std::string question;
    std::string posture;
};

// Local-only planning. The caller selects which public context can shape an outbound request.
Json web_decision(int port, const std::string& alias, const std::string& instruction, const Json& context,
                  const Json& properties, const std::atomic<Id>& generation, Id expected);

// llama.cpp's loopback chat endpoint. The generation changes on interruption.
ModelResult infer(int port, const std::string& alias, const Context&, bool investigating, const Json& dialogue,
                  const std::string* rgb, const std::string* baseline_rgb, const std::atomic<Id>& generation,
                  Id expected, const std::string& posture = {}, const FileReader& files = {});
} // namespace thinkbot
