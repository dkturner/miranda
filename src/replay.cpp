#include "thinkbot/robot.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <stdexcept>

namespace thinkbot {
namespace {
Time seconds(const Json& value, Time maximum) {
    if (!value.is_number_integer() || value < 0 || value > maximum)
        throw std::runtime_error("invalid replay time");
    return value.get<Time>();
}
std::string short_text(const Json& value, std::size_t limit = 2048) {
    auto s = value.get<std::string>();
    if (s.empty() || s.size() > limit) throw std::runtime_error("invalid fixture text length");
    return s;
}
Json measurement(const Json& body) {
    double value = body.at("value").get<double>();
    if (!std::isfinite(value)) throw std::runtime_error("invalid measurement");
    return {{"feature", short_text(body.at("feature"), 128)}, {"value", value},
            {"unit", short_text(body.at("unit"), 32)}};
}
// Stable fingerprint to catch accidental fixture changes between replay invocations.
std::string fingerprint(const std::string& contents) {
    std::uint64_t h = 14695981039346656037ULL;
    for (unsigned char byte : contents) h = (h ^ byte) * 1099511628211ULL;
    return std::to_string(h);
}
bool comparable(const Json& a, const Json& b) {
    return a.at("feature") == b.at("feature") && a.at("unit") == b.at("unit");
}
}
Fixture Fixture::load(const std::filesystem::path& path) {
    if (std::filesystem::file_size(path) > 4*1024*1024) throw std::runtime_error("fixture exceeds 4 MiB");
    std::ifstream file(path);
    Json j = Json::parse(file);
    Fixture f;
    f.identity = short_text(j.at("name"), 128) + "/" + fingerprint(j.dump());
    f.start = seconds(j.at("start_utc"), 4102444800LL);
    f.end = f.start + seconds(j.at("duration_s"), 86400*7);
    f.script = j.at("script");
    short_text(f.script.at("hypothesis"));
    short_text(f.script.at("task"));
    short_text(f.script.at("reply"));
    if (!seconds(f.script.at("after_s"), 86400)) throw std::runtime_error("follow-up delay must be positive");
    auto timestamp = [&](const Json& entry) {
        return f.start + seconds(entry.at("at_s"), f.end - f.start);
    };
    if (!j.at("inputs").is_array() || !j.at("camera").is_array()) throw std::runtime_error("expected input arrays");
    for (const auto& input : j.at("inputs")) {
        auto kind = input.at("kind").get<std::string>();
        Json body;
        if (kind == "observation") body = measurement(input);
        else if (kind == "transcript") body = {{"text", short_text(input.at("text"))}};
        else throw std::runtime_error("unknown replay input kind: " + kind);
        f.inputs.push_back({timestamp(input), kind, std::move(body)});
    }
    for (const auto& frame : j.at("camera"))
        f.frames.push_back({timestamp(frame), measurement(frame)});
    auto by_time = [](const auto& a, const auto& b) { return a.at < b.at; };
    std::stable_sort(f.inputs.begin(), f.inputs.end(), by_time);
    std::stable_sort(f.frames.begin(), f.frames.end(), by_time);
    return f;
}
std::optional<Reading> Fixture::next_frame(Time after, Time deadline) const {
    auto it = std::upper_bound(frames.begin(), frames.end(), after,
                               [](Time t, const Reading& reading) { return t < reading.at; });
    if (it != frames.end() && it->at <= deadline) return *it;
    return {};
}

ScriptedModel::ScriptedModel(Json script) : script_(std::move(script)) {}
Decision ScriptedModel::decide(const Context& c) {
    const auto& e = c.trigger;
    if (e.kind == "observation" && c.previous && comparable(c.previous->body, e.body) &&
        c.previous->body.at("value") != e.body.at("value")) {
        return Investigate{script_.at("hypothesis"), script_.at("task"), script_.at("after_s")};
    }
    if (e.kind == "transcript") return Speak{script_.at("reply")};
    if (e.kind == "intention_due") return InspectCamera{};
    if (e.kind == "camera_missing") {
        return Revise{c.work.value().belief + " No fresh frame was available to test it.", "Follow-up ended without a frame."};
    }
    if (e.kind == "camera_frame") {
        const auto& anchor = c.work.value().anchor.body;
        if (!comparable(anchor, e.body)) {
            return Revise{c.work.value().belief + " The frame lacks a comparable measurement.",
                          "Received a frame with a different measurement."};
        }
        auto result = anchor.at("value") == e.body.at("value") ? " was unchanged at " : " changed from ";
        std::string comparison = anchor.at("feature").get<std::string>() + result + anchor.at("value").dump();
        if (anchor.at("value") != e.body.at("value")) comparison += " to " + e.body.at("value").dump();
        comparison += " " + anchor.at("unit").get<std::string>() + ".";
        return Revise{c.work.value().belief + " " + comparison + " The cause remains uncertain.", comparison};
    }
    return {};
}
}
