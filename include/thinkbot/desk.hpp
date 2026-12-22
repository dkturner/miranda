#pragma once
#include "thinkbot/robot.hpp"
#include <algorithm>
#include <array>

namespace thinkbot {
// The monitor carries the current document independently of the activity event cursor.
struct DeskState {
    std::string posture;  // Empty when there is no avatar.
    std::string kind, title;
    using Section = std::array<std::string, 3>;  // Heading, optional source URL, plain text.
    std::vector<Section> sections;

    void command(const std::string& target) {
        if (target == "sit" || target == "stand")
            posture = target;
    }
    void notebook(const std::string& heading, const std::string& text) {
        if (posture.empty() || kind == "web" || kind == "python")
            return;
        kind = "notebook";
        title = heading;
        sections = {{heading, "", text}};
    }
    static Section article(const Json& page) {
        return {page.at("title"), page.at("url"), page.at("excerpt")};
    }
    void search(const std::string& query, const Json& hits) {
        kind = "web";
        title = query;
        sections.clear();
        for (const auto& hit : hits)
            sections.push_back({hit.at("title"), hit.at("url"), hit.at("snippet")});
    }
    void research(const Json& result) {
        kind = "web";
        title = result.value("target", std::string("Web lookup"));
        sections.clear();
        for (const auto& page : result.at("pages"))
            sections.push_back(article(page));
        if (sections.empty())
            sections.push_back({"Search", "", result.value("error", std::string("No readable sources."))});
    }
    void read(const Json& page) {
        // Keep the other results available when switching between sources from one search.
        if (kind == "web") {
            for (auto it = sections.begin(); it != sections.end(); ++it)
                if ((*it)[1] == page.at("url").get_ref<const std::string&>()) {
                    *it = article(page);
                    std::rotate(sections.begin(), it, it + 1);
                    return;
                }
        }
        kind = "web";
        title = page.value("lookup", page.at("title").get<std::string>());
        sections = {article(page)};
    }
    void python(const Json& experiment) {
        kind = "python";
        title = experiment.at("purpose");
        sections = {{"Python", "", experiment.at("code")}};
        if (experiment.contains("exit_status"))
            sections.push_back({"Output (exit " + experiment.at("exit_status").dump() + ")", "", experiment.at("output")});
    }
};
} // namespace thinkbot
