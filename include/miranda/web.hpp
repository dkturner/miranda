#pragma once
#include "miranda/robot.hpp"
#include <atomic>
#include <functional>

namespace miranda {
using ResearchProgress = std::function<void(const std::string&)>;
using SearchPreview = std::function<void(const std::string& query, const Json& hits, const std::atomic<Id>&, Id)>;
Json research(int port, const std::string& alias, Time now, const std::string& request,
              const Json& public_history, const std::atomic<Id>& token, Id expected,
              const ResearchProgress& progress, const SearchPreview& preview = {}, bool article_question = false);
// A relative URL is accepted only when resolving a link against an already validated base.
std::string web_url(const std::string& value, const std::string& base = {});
Json extract_web_page(const std::string& url, const std::string& type, const std::string& body);
Json search_results(const std::string& rss);
Json open_web_page(const std::string& url, const std::atomic<Id>& token, Id expected);
} // namespace miranda
