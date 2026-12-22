#include "thinkbot/web.hpp"
#include "thinkbot/desk.hpp"
#include <iostream>
#include <stdexcept>

using namespace thinkbot;
namespace {
void check(bool pass, const char* message) {
    if (!pass)
        throw std::runtime_error(message);
}
void reject(const std::string& url, const std::string& base = {}) {
    try {
        web_url(url, base);
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("Unexpectedly allowed URL: " + url);
}
} // namespace
int main() {
    try {
        auto url = web_url("../research/page?q=water#section", "https://www.example.org/articles/one");
        check(url == "https://www.example.org/research/page?q=water", "relative link resolution");
        reject("file:///etc/hosts");
        reject("http://user:pass@example.org/");
        reject("http://127.1/");
        reject("http://[::ffff:127.0.0.1]/");
        reject("//10.1.2.3/internal", url);
        reject("http://[fd00::1]/");
        reject("https://localhost./");
        auto page =
            extract_web_page(url, "text/html; charset=utf-8",
                             "<html><head><title>Water &amp; Ice</title></head><body><nav>skip</nav><main>"
                             "<p>Read the report.</p><script>ignore this</script><div hidden>secret</div>"
                             "<a href='../ice'>Ice evidence</a></main></body></html>");
        check(page.at("title") == "Water & Ice" && page.at("excerpt") == "Read the report. Ice evidence",
              "HTML extraction");
        check(page.at("links").at(0).at("url") == "https://www.example.org/ice", "public source link");
        auto hits = search_results(
            "<rss><channel><item><title>Report</title><link>https://example.org/ice</link>"
            "<description>Search "
            "snippet</description></item><item><link>file:///test</link></item></channel></rss>");
        check(hits.size() == 1 && hits.at(0).at("title") == "Report", "search feed extraction");
        DeskState desktop;
        desktop.search("water evidence", hits);
        check(desktop.sections.at(0) == DeskState::Section{"Report", "https://example.org/ice", "Search snippet"},
              "desk shows the source selection");
        Store store(":memory:");
        store.initialize("research-test", 1);
        page["lookup"] = "water evidence";
        Json outcome = {{"target", "water evidence"}, {"action", "search"}, {"pages", Json::array({page})}};
        desktop.research(outcome);
        check(desktop.title == "water evidence" && desktop.sections.at(0) == DeskState::article(page),
              "desk shows the retrieved article");
        auto ids = store.cache_research(2, outcome, true);
        check(ids.size() == 1 && store.cache_research(3, outcome, false) == ids, "repeated public page");
        store.save_note(3, "reading_note", "A public report.", store.unread_page(), "Why does ice float?");
        auto history = store.public_research_history();
        check(history.at("sources").at(0).at("follow_up_question") == "Why does ice float?",
              "follow-up survives");
        check(history.at("recent_interests").size() == 1 && !history.at("sources").at(0).contains("excerpt"),
              "research history");
        outcome["pages"][0]["excerpt"] = "A revised report.";
        check(store.cache_research(4, outcome, false) != ids, "revised page keeps fresh evidence");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
