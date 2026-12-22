#include "miranda/notebook.hpp"
#include "miranda/inference.hpp"
#include <algorithm>
#include <chrono>

namespace miranda {
Notebook::Notebook(Store& store, int port, std::string alias, bool internet, int batch_size,
                   std::atomic<Id>& generation, Time start, const PythonTool& python, ResearchProgress progress,
                   SearchPreview preview, FileReader files)
    : store_(store), python_(python), files_(std::move(files)), port_(port), batch_size_(batch_size), alias_(std::move(alias)),
      internet_(internet), generation_(generation), progress_(std::move(progress)), preview_(std::move(preview)), next_work_(start + 2) {}

Notebook::~Notebook() { cancel_python_.request_stop(); }

std::vector<Notebook::Update> Notebook::tick(Time now, bool available, DeskState& desk) {
    if (!port_)
        return {};
    if (job_.valid()) {
        if (!available && expected_ == generation_.load())
            ++generation_;
        if (expected_ != generation_.load())
            cancel_python_.request_stop();
        if (job_.wait_for(std::chrono::seconds(0)) != std::future_status::ready)
            return {};
        bool obsolete = generation_.load() != expected_;
        Json result;
        try {
            result = job_.get();
        } catch (const std::exception& e) {
            if (!obsolete) {
                if (phase_ == "sleep") {
                    next_sleep_ = now + sleep_retry_seconds_;
                    sleep_retry_seconds_ = std::min(60, 2 * sleep_retry_seconds_);
                    return {{"wake", std::string("Memory consolidation deferred. ") + e.what()}};
                }
                if (phase_ == "fetch") {
                    next_fetch_ = now + 60;
                    return {{"network", std::string("Web research deferred for a minute. ") + e.what()}};
                }
                failures_ = std::min(5, failures_ + 1);
                next_work_ = now + (1 << failures_);
                return {
                    {phase_ == "sleep" ? "wake" : "model", std::string("Notebook work deferred. ") + e.what()}};
            }
        }
        if (obsolete) {
            if (phase_ == "sleep") {
                next_sleep_ = now + sleep_retry_seconds_;
                sleep_retry_seconds_ = std::min(60, 2 * sleep_retry_seconds_);
                return {{"wake", "Memory consolidation interrupted. Its evidence is queued."}};
            }
            if (phase_ == "python") {
                if (desk.kind == "python" && desk.sections.size() == 1)
                    desk.sections.push_back({"Output", "", "Experiment interrupted."});
                return {{"python_result", "Experiment interrupted."}};
            }
            return {};
        }
        if (phase_ == "fetch") {
            if (result.is_null())
                return {};
            const auto& pages = result.at("pages");
            store_.cache_research(now, result, true);
            if (!desk.posture.empty()) desk.research(result);
            if (pages.empty())
                return {{"network", result.value("error", std::string("No readable source."))}};
            std::vector<Update> updates;
            for (const auto& page : pages)
                updates.emplace_back("source", page.at("title").get<std::string>() + " — " +
                                                   page.at("url").get<std::string>());
            return updates;
        }
        failures_ = 0;
        if (phase_ == "python") {
            store_.save_experiment(now, result);
            if (!desk.posture.empty()) desk.python(result);
            auto output = result.at("output").get<std::string>();
            auto status = result.at("exit_status").get<int>();
            std::string label = status == 0 ? "Completed" : "Failed (status " + std::to_string(status) + ")";
            return {{"python_result", label + (output.empty() ? " with no output." : " · " + output)}};
        }
        desk.command(result.value("posture", std::string{}));
        if (phase_ == "reading") {
            auto note = result.at("summary").get<std::string>();
            std::optional<std::string> question;
            if (result.contains("question"))
                question = result.at("question").get<std::string>();
            store_.save_note(now, "reading_note", note, inputs_, question);
            std::vector<Update> entries = {
                {"reading", inputs_.at(0).at("body").at("title").get<std::string>() + " — " + note}};
            if (question && !question->empty())
                entries.emplace_back("question", *question);
            return entries;
        }
        if (result.contains("code")) {
            result.erase("posture");
            if (!desk.posture.empty()) desk.python(result);
            phase_ = "python";
            next_python_ = now + 45;
            cancel_python_ = std::stop_source{};
            auto purpose = result.at("purpose").get<std::string>();
            auto token = cancel_python_.get_token();
            job_ = std::async(std::launch::async, [this, experiment = std::move(result), token]() mutable {
                std::pair<int, std::string> outcome;
                try {
                    outcome = python_.run(experiment.at("code").get<std::string>(),
                                          experiment.at("packages").get<std::vector<std::string>>(),
                                          [token] { return token.stop_requested(); });
                } catch (const std::exception& e) {
                    outcome = {1, std::string("Sandbox runner failed. ") + e.what()};
                }
                auto& [status, output] = outcome;
                experiment["exit_status"] = status;
                experiment["output"] = output;
                return experiment;
            });
            return {{"python", std::move(purpose)}};
        }
        auto note = result.at("summary").get<std::string>();
        if (phase_ == "sleep") {
            store_.save_note(now, "long_term_memory", note, inputs_);
            next_sleep_ = now + 60;
            sleep_retry_seconds_ = 4;
            if (note.empty())
                return {{"wake", "Review complete. Nothing new to remember."}};
            return {{"memory", note}, {"wake", "Memory saved. Returning to awake work."}};
        }
        store_.save_reflection(note);
        desk.notebook("Notebook", note);
        next_work_ = now + 3;
        return {{"reflection", note}};
    }
    if (!available || now < next_work_)
        return {};
    const auto state = store_.notebook_state();
    inputs_ = store_.unconsolidated(batch_size_);
    expected_ = generation_.load();
    std::vector<Update> updates;
    if (now >= next_sleep_ && inputs_.size() == static_cast<size_t>(batch_size_)) {
        phase_ = "sleep";
        updates.emplace_back("sleep", "Organizing " + std::to_string(inputs_.size()) +
                                          " experiences into long-term memory.");
    } else {
        auto page = store_.unread_page();
        if (!page.empty()) {
            phase_ = "reading";
            inputs_ = std::move(page);
            if (!desk.posture.empty()) desk.read(inputs_.at(0).at("body"));
        } else if (internet_ && now >= next_fetch_ && now >= state.at("fetched_at").get<Time>() + 90) {
            phase_ = "fetch";
            next_fetch_ = now + 90;
            auto history = store_.public_research_history();
            job_ = std::async(std::launch::async, [this, now, history = std::move(history)] {
                return research(port_, alias_, now, "", history, generation_, expected_, progress_, preview_);
            });
            return {{"network", "Choosing a public research question."}};
        } else {
            phase_ = "reflection";
        }
    }
    Json body = {{"evidence", inputs_}};
    if (phase_ == "reading") {
        const auto& page = inputs_.at(0).at("body");
        body["public_reading"] = page.contains("lookup") && !page.contains("answering_task");
    } else if (phase_ == "reflection") {
        body["long_term_memory"] = store_.memories();
        body["last_reflection"] = state.at("reflection");
    }
    if (phase_ == "reflection" && internet_)
        body["public_research_history"] = store_.public_research_history();
    if (phase_ == "reflection" && python_.run) {
        body["last_experiment"] = store_.last_experiment();
        if (now >= next_python_)
            body["python_packages"] = python_.packages;
    }
    // Retain complete originals in SQLite while bounding excerpts in model context.
    for (auto& evidence : body["evidence"]) {
        auto& entry = evidence["body"];
        if (phase_ == "sleep") {
            evidence.erase("id");
            entry.erase("evidence_id");
        }
        const auto& kind = evidence.at("kind");
        if (kind != "python_result" && !entry.contains("text"))
            continue;
        if (kind == "python_result")
            entry.erase("code");
        auto& text = entry.at(kind == "python_result" ? "output" : "text").get_ref<std::string&>();
        size_t limit = 640;
        if (text.size() <= limit)
            continue;
        while ((static_cast<unsigned char>(text[limit]) & 0xc0) == 0x80)
            --limit;
        text.resize(limit);
        entry["excerpted"] = true;
    }
    Context context{now, 0, Event{0, now, phase_, "notebook", std::move(body), {}}, {}, {}};
    job_ = std::async(std::launch::async, [this, context = std::move(context), posture = desk.posture] {
        auto result =
            infer(port_, alias_, context, false, Json::array(), nullptr, nullptr, generation_, expected_, posture, files_);
        if (context.trigger.kind == "reading") {
            Json note = {{"summary", result.summary}, {"posture", result.posture}};
            if (context.trigger.body.value("public_reading", false))
                note["question"] = result.question;
            return note;
        }
        if (!result.code.empty())
            return Json{{"purpose", result.summary}, {"posture", result.posture}, {"code", result.code}, {"packages", result.packages}};
        return Json{{"summary", result.summary}, {"posture", result.posture}};
    });
    return updates;
}
} // namespace miranda
