#include "miranda/service.hpp"
#include "miranda/inference.hpp"
#include "miranda/notebook.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>

namespace miranda {
namespace {
Time utc() {
    return std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch())
        .count();
}
bool routine_camera_work(const Event& e) {
    return e.kind == "observation" || e.kind == "idle_review";
}
int brightness(const std::string& rgb) {
    std::int64_t sum = 0;
    const auto* p = reinterpret_cast<const unsigned char*>(rgb.data());
    for (std::size_t i = 0; i < rgb.size(); i += 3)
        sum += 54 * p[i] + 183 * p[i + 1] + 19 * p[i + 2];
    return static_cast<int>(sum / (256 * (rgb.size() / 3)));
}
bool scene_changed(const Pixels& previous, const Pixels& current) {
    const int exposure = current.brightness - previous.brightness;
    if (std::abs(exposure) >= 48)
        return true;  // A light switching off can matter even in a uniform view.

    int samples = 0, changed = 0;
    for (size_t i = 0; i < current.rgb.size(); i += 17 * 3) {
        int difference = 0;
        for (size_t channel = 0; channel < 3; ++channel) {
            int delta = static_cast<unsigned char>(current.rgb[i + channel]) -
                        static_cast<unsigned char>(previous.rgb[i + channel]);
            difference += std::abs(delta - exposure);
        }
        if (difference >= 3 * 28)
            ++changed;
        ++samples;
    }
    // Look for local motion or colour changes after compensating for auto-exposure.
    return changed * 20 >= samples;
}
Json measurement(int level) {
    return {{"feature", "mean image brightness"}, {"value", level}, {"unit", "levels (0–255)"}};
}
Decision scene_decision(const Context& c, bool investigating) {
    const auto& e = c.trigger;
    if (e.kind == "observation" && c.previous && !investigating) {
        int change = e.body.at("value").get<int>() - c.previous->body.at("value").get<int>();
        if (std::abs(change) >= 8)
            return Investigate{change > 0 ? "The view may be getting brighter."
                                          : "The view may be getting darker.",
                               "Check whether the change in brightness holds.", 8};
    }
    if (e.kind == "intention_due")
        return InspectCamera{};
    if (e.kind == "camera_missing")
        return Revise{c.work->belief + " The check is inconclusive.", "No fresh frame arrived."};
    if (e.kind == "camera_frame") {
        int previous = c.work->anchor.body.at("value"), current = e.body.at("value");
        std::string result = "Brightness measured " + std::to_string(previous) + " before and " +
                             std::to_string(current) + " at the follow-up.";
        std::optional<std::string> speech;
        if (std::abs(current - previous) >= 8)
            speech = current > previous ? "The view has grown brighter since my last check."
                                        : "The view has grown darker since my last check.";
        return Revise{c.work->belief + " " + result, result, speech};
    }
    return {};
}
} // namespace
ThinkingService::ThinkingService(const std::string& database, std::string source, int model_port,
                                 std::string model_alias, std::optional<bool> internet, int sleep_batch,
                                 PythonTool::Runner python_runner, std::vector<std::string> python_packages, bool avatar, FileReader file_reader)
    : store_(database), source_(std::move(source)), model_port_(model_port), model_alias_(std::move(model_alias)),
      internet_(internet.value_or(model_port != 0)), sleep_batch_(sleep_batch), python_{std::move(python_runner), std::move(python_packages)}, files_(std::move(file_reader)) {
    if (sleep_batch < 2 || sleep_batch > 12 || (internet_ && !model_port))
        throw std::invalid_argument("Notebook needs a batch size of 2–12 and a local model for internet reading");
    if (model_port < 0 || model_port > 65535 || model_alias_.empty())
        throw std::invalid_argument("invalid model configuration");
    store_.initialize("vision-service/v1/" + source_, utc());
    active_tasks_ = store_.active_tasks();
    if (avatar) {
        desk_.posture = "stand";
        if (auto document = store_.last_desk_document()) {
            if (document->kind == "web_page") desk_.read(document->body);
            else desk_.python(document->body);
        } else {
            auto reflection = store_.notebook_state().at("reflection").get<std::string>();
            if (!reflection.empty()) desk_.notebook("Notebook", reflection);
            else if (model_port_) desk_.notebook("Desk ready", "No web page or Python experiment open yet.");
            else desk_.notebook("Offline desk", "Run the live viewer to see web pages and Python here.");
        }
    }
    worker_ = std::jthread([this] {
        try {
            run();
        } catch (const std::exception& e) {
            std::lock_guard lock(mutex_);
            error_ = e.what();
            stopping_ = true;
        }
    });
}
ThinkingService::~ThinkingService() { stop(); }
void ThinkingService::stop() {
    {
        std::lock_guard lock(mutex_);
        stopping_ = true;
        ++generation_;
        ++background_generation_;
    }
    wake_.notify_one();
    if (worker_.joinable())
        worker_.join();
}
void ThinkingService::submit_frame(std::string rgb) {
    if (rgb.size() != width * height * 3)
        throw std::invalid_argument("expected a 320 by 180 RGB frame");
    int level = brightness(rgb);
    {
        std::lock_guard lock(mutex_);
        if (stopping_)
            throw std::runtime_error(error_.empty() ? "service stopped" : error_);
        incoming_ = std::make_shared<Pixels>(Pixels{++frame_sequence_, utc(), std::move(rgb), level});
        seen_ = incoming_;
    }
    wake_.notify_one();
}
void ThinkingService::submit_transcript(std::string text) {
    if (text.empty() || text.size() > 4096)
        throw std::invalid_argument("invalid transcript length");
    {
        std::lock_guard lock(mutex_);
        if (stopping_)
            throw std::runtime_error("service stopped");
        if (transcripts_.size() >= 16)
            throw std::runtime_error("transcript queue full");
        transcripts_.push_back(std::move(text));
        listening_ = false;
        ++generation_;
        ++background_generation_;
    }
    wake_.notify_one();
}
void ThinkingService::listening(bool active) {
    {
        std::lock_guard lock(mutex_);
        if (active && !listening_)
            ++background_generation_;
        listening_ = active;
    }
    wake_.notify_one();
}
void ThinkingService::device_status(const std::string& text) {
    if (!text.empty())
        publish(utc(), "audio", text.substr(0, 320));
}
void ThinkingService::playback_result(Id caption, std::string status) {
    if (status != "delivered" && status != "interrupted" && status != "failed")
        throw std::invalid_argument("invalid playback status");
    {
        std::lock_guard lock(mutex_);
        if (stopping_)
            return;
        playback_.emplace_back(caption, std::move(status));
    }
    wake_.notify_one();
}
void ThinkingService::publish(Time at, std::string kind, std::string text, Id caption) {
    std::lock_guard lock(mutex_);
    history_.push_back({++event_sequence_, at, std::move(kind), std::move(text), caption});
    if (history_.size() > 128)
        history_.pop_front();
}
ViewState ThinkingService::poll(Id after_event, Id after_frame) const {
    std::lock_guard lock(mutex_);
    ViewState v{{}, seen_ && seen_->id > after_frame ? seen_ : nullptr, error_, desk_, active_tasks_};
    for (const auto& e : history_)
        if (e.id > after_event)
            v.events.push_back(e);
    return v;
}
void ThinkingService::run() {
    std::optional<Event> last_reported_scene;
    Time last_observation = 0, last_review = utc();
    Time next_review = utc() + 60;
    bool first_look = true;
    int quiet_reviews = 0;
    Time clock = store_.now();
    std::shared_ptr<const Pixels> latest;
    std::deque<std::pair<std::string, std::shared_ptr<const Pixels>>> photos;
    std::pair<std::string, std::shared_ptr<const Pixels>> baseline_photo;
    auto photo_for = [&](const Event& event) -> std::shared_ptr<const Pixels> {
        const auto key = event.body.value("frame_key", std::string{});
        if (baseline_photo.first == key && baseline_photo.second)
            return baseline_photo.second;
        for (const auto& [id, photo] : photos)
            if (id == key)
                return photo;
        return {};
    };
    const auto session = std::to_string(std::chrono::system_clock::now().time_since_epoch().count());
    auto reading = [&](const std::shared_ptr<const Pixels>& frame) {
        const auto key = session + "/" + std::to_string(frame->id);
        if (photos.empty() || photos.back().first != key)
            photos.emplace_back(key, frame);
        if (photos.size() > 8)
            photos.pop_front();
        auto body = measurement(frame->brightness);
        body["frame_key"] = key;
        return body;
    };
    // Speech intent may survive a crash. Only an action committed in this
    // service session and conversational turn may reach the physical speaker.
    Id recovered_action = 0, speech_generation = -1;
    for (const auto& action : store_.pending_actions())
        recovered_action = std::max(recovered_action, action.id);
    Time retry_at = 0;
    int retry_delay = 2;
    std::shared_ptr<const Pixels> last_sample;
    const ResearchProgress progress = [this](const std::string& text) { publish(utc(), "network", text); };
    const SearchPreview preview = [this](const std::string& query, const Json& hits, const std::atomic<Id>& token, Id expected) {
        std::lock_guard lock(mutex_);
        if (!desk_.posture.empty() && token.load() == expected)
            desk_.search(query, hits);
    };
    Notebook notebook(store_, model_port_, model_alias_, internet_, sleep_batch_, background_generation_, clock,
                      python_, progress, preview, files_);
    Id lookup_trigger = 0, lookup_generation = 0;
    std::vector<Id> lookup_sources;
    Json lookup;
    publish(clock, "attention",
            model_port_ ? (internet_ ? "Awake. Local model and public web research enabled."
                                     : "Awake. Local model enabled. Internet off.")
                        : "Waiting for a camera frame.");
    if (python_.run)
        publish(clock, "python",
                "Python sandbox ready. " + std::to_string(python_.packages.size()) +
                    " packages available for experiments.");
    for (;;) {
        std::shared_ptr<const Pixels> incoming;
        std::deque<std::string> transcripts;
        std::deque<std::pair<Id, std::string>> playback;
        Id generation, background_generation;
        bool listening, stopping;
        {
            std::unique_lock lock(mutex_);
            wake_.wait_for(lock, std::chrono::milliseconds(250),
                           [&] { return incoming_ || !transcripts_.empty() || !playback_.empty() || stopping_; });
            stopping = stopping_;
            playback.swap(playback_);
            incoming.swap(incoming_);
            transcripts.swap(transcripts_);
            generation = generation_.load();
            background_generation = background_generation_.load();
            listening = listening_;
        }
        for (const auto& [caption, status] : playback)
            store_.record_playback(utc(), caption, status);
        Time now = std::max(clock, utc());
        if (now != clock) {
            store_.advance(now);
            clock = now;
        }
        for (auto& text : transcripts) {
            store_.record_transcript(now, text);
            publish(now, "heard", text);
            retry_at = 0;
        }
        if (stopping)
            return;
        if (incoming) {
            latest = std::move(incoming);
            const bool eligible = now >= last_observation + 2 && now >= retry_at;
            if (!last_sample || (eligible && (model_port_ ? scene_changed(*last_sample, *latest)
                                                          : std::abs(latest->brightness - last_sample->brightness) >= 8))) {
                auto body = reading(latest);
                store_.ingest("vision/" + body.at("frame_key").get<std::string>(), latest->at, "observation", source_,
                              body);
                last_observation = now;
                last_sample = latest;
                quiet_reviews = 0;
                if (first_look) {
                    next_review = now;
                    first_look = false;
                } else {
                    next_review = std::min(next_review, now + 60);
                }
            }
        }
        if (auto due = store_.next_due(); due && *due <= now)
            store_.activate_due(now);
        if (model_port_ && !listening && now >= next_review && now >= retry_at && !store_.investigating()) {
            store_.request_review(now);
            next_review = now + 60;
        }
        if (model_port_) {
            if (!listening && now >= retry_at) store_.activate_task(now);
            auto due = store_.next_due();
            auto pending = store_.context();
            bool available = (!pending || (notebook.sleeping() && routine_camera_work(pending->trigger))) &&
                             store_.pending_actions().empty() && (!due || *due > now+2);
            std::vector<Notebook::Update> updates;
            {
                std::lock_guard lock(mutex_);
                if (stopping_) return;
                const auto before = background_generation_.load();
                updates = notebook.tick(now, available && !listening_ && transcripts_.empty(), desk_);
                if (!updates.empty()) active_tasks_ = store_.active_tasks();
                if (background_generation == before) background_generation = background_generation_.load();
            }
            for (auto& [kind,text] : updates) publish(now,std::move(kind),std::move(text));
        }
        do {
            for (const auto& action : store_.pending_actions()) {
                if (action.kind == "speak") {
                    auto caption = action.args;
                    if (action.id > recovered_action && speech_generation == generation) {
                        caption["playback_session"] = session;
                        caption["generation"] = generation;
                    }
                    store_.finish(action, now, "caption", "viewer", caption);
                } else if (latest && latest->at > action.requested && latest->at <= action.requested + 5) {
                    store_.finish(action, latest->at, "camera_frame", source_, reading(latest));
                } else if (now >= action.requested + 5) {
                    store_.finish(action, now, "camera_missing", source_, {{"reason", "fresh frame timeout"}});
                }
            }
            auto c = store_.context(model_port_ != 0);
            if (!c)
                break;
            const auto& e = c->trigger;
            if (notebook.sleeping() && routine_camera_work(e))
                break;
            if (e.kind == "transcript" && e.id == lookup_trigger && generation != lookup_generation) {
                // A newer confirmed turn interrupted this lookup. Keep the transcript in dialogue
                // history without issuing its web requests or speaking its obsolete answer again.
                store_.commit(*c, Decision{});
                continue;
            }
            const auto& image_event = e.kind == "idle_review" && c->previous ? *c->previous : e;
            auto image = photo_for(image_event);
            // SQLite retains measurements across restarts, but frame pixels live only in RAM.
            // Drain superseded observations without describing them as the current view.
            if (model_port_ && e.kind == "observation" && (!image || image != last_sample)) {
                store_.commit(*c, Decision{});
                continue;
            }
            const bool archived_followup = model_port_ && e.kind == "camera_frame" && !image;
            const bool use_model = model_port_ && !archived_followup &&
                                   (e.kind == "observation" || e.kind == "camera_frame" ||
                                    e.kind == "transcript" || e.kind == "task_step" || e.kind == "idle_review");
            const bool background = use_model && e.kind != "transcript";
            if (background && listening)
                break;
            const auto& token = background ? background_generation_ : generation_;
            const Id expected = background ? background_generation : generation;
            Decision d;
            std::string posture;
            std::string summary;
            if (use_model) {
                if (now < retry_at)
                    break;
                const std::string* rgb = nullptr;
                if (e.kind == "transcript" && latest && now - latest->at <= 5)
                    rgb = &latest->rgb;
                if (image)
                    rgb = &image->rgb;
                auto anchor = c->work ? photo_for(c->work->anchor) : nullptr;
                if (c->work)
                    c->work->anchor.body["model_summary"] = store_.summary(c->work->anchor.id);
                if (e.kind == "observation" && last_reported_scene)
                    c->previous = last_reported_scene;
                else if (c->previous && e.kind != "observation")
                    c->previous->body["model_summary"] = store_.summary(c->previous->id);
                try {
                    Json memory = Json::array();
                    if (e.kind == "transcript") {
                        memory = {{"dialogue", store_.dialogue(e.id)}, {"tasks",store_.recent_tasks()},
                                  {"long_term_memory", store_.memories(e.body.at("text").get<std::string>())}};
                        auto public_history = store_.public_research_history();
                        memory["research_notebook"] = public_history;
                        if (internet_) {
                            if (lookup_trigger != e.id) {
                                lookup_trigger = e.id;
                                lookup_generation = expected;
                                lookup_sources.clear();
                                try {
                                    lookup = research(model_port_, model_alias_, now,
                                                      e.body.at("text").get<std::string>(), public_history,
                                                      token, expected, progress, preview);
                                } catch (const std::exception& error) {
                                    if (token.load() != expected)
                                        break;
                                    lookup = {{"pages", Json::array()},
                                              {"error", std::string("Lookup unavailable. ") + error.what()}};
                                }
                                if (token.load() != expected)
                                    break;
                                if (!lookup.is_null()) {
                                    const auto& pages = lookup.at("pages");
                                    lookup_sources = store_.cache_research(utc(), lookup, false);
                                    {
                                        std::lock_guard lock(mutex_);
                                        active_tasks_ = store_.active_tasks();
                                        if (!desk_.posture.empty() && token.load() == expected) desk_.research(lookup);
                                    }
                                    for (const auto& page : pages)
                                        publish(utc(), "source",
                                                page.at("title").get<std::string>() + " — " +
                                                    page.at("url").get<std::string>());
                                    if (lookup.contains("error"))
                                        publish(utc(), "network", lookup.at("error").get<std::string>());
                                }
                            }
                            if (!lookup.is_null()) {
                                auto cited = lookup;
                                for (auto& page : cited.at("pages")) {
                                    page.erase("links");
                                    auto& excerpt = page.at("excerpt").get_ref<std::string&>();
                                    size_t limit = 4000;
                                    if (excerpt.size() > limit) {
                                        while ((static_cast<unsigned char>(excerpt[limit]) & 0xc0) == 0x80)
                                            --limit;
                                        excerpt.resize(limit);
                                    }
                                }
                                memory["web_research"] = std::move(cited);
                                c->web_sources = lookup_sources;
                            }
                        }
                        auto experiment = store_.last_experiment();
                        if (!experiment.is_null()) {
                            experiment.erase("code");
                            memory["last_experiment"] = std::move(experiment);
                        }
                    }
                    if (e.kind == "idle_review")
                        memory = {{"dialogue", store_.dialogue(e.id)},
                                  {"investigations", store_.recent_investigations()}, {"long_term_memory",store_.memories()}};
                    if (e.kind == "task_step" && e.body.at("kind") == "article_question") {
                        const bool requested = e.body.at("offset") != 0;
                        memory = {{"can_search",internet_ && !requested}};
                        auto result = requested ? store_.task_research(e.id, c->web_sources) : Json(nullptr);
                        if (requested && internet_ && result.is_null()) {
                            result = research(model_port_, model_alias_, now, e.body.at("goal"), Json::object(),
                                              token, expected, progress, preview, true);
                            if (token.load() != expected) break;
                            for (auto& page : result.at("pages")) page["answering_task"] = e.body.at("task_id");
                            c->web_sources = store_.cache_research(utc(), result, false, e.id);
                            {
                                std::lock_guard lock(mutex_);
                                active_tasks_ = store_.active_tasks();
                                if (!desk_.posture.empty() && token.load() == expected) desk_.research(result);
                            }
                        }
                        if (!result.is_null()) memory["lookup"] = std::move(result);
                    }
                    auto result = infer(model_port_, model_alias_, *c, store_.investigating(), memory, rgb,
                                        anchor ? &anchor->rgb : nullptr, token, expected, desk_.posture, files_);
                    posture = std::move(result.posture);
                    d = std::move(result.decision);
                    summary = std::move(result.summary);
                } catch (const std::exception& ex) {
                    if (token.load() == expected) {
                        publish(utc(), "model", std::string(ex.what()) + ". Input retained for retry.");
                        retry_at = utc() + retry_delay;
                        retry_delay = std::min(30, retry_delay * 2);
                    }
                    break;
                }
                retry_at = 0;
                retry_delay = 2;
            } else if (archived_followup) {
                auto outcome = "Recorded follow-up brightness was " + e.body.at("value").dump() +
                               " / 255. The follow-up image was not retained.";
                d = Revise{c->work->belief + " The visual comparison is inconclusive.", outcome};
            } else {
                d = scene_decision(*c, store_.investigating());
            }
            {
                std::lock_guard lock(mutex_);
                if (token.load() != expected || stopping_)
                    break;
                // Inference has no database transaction. Apply a valid result at completion time.
                if (use_model && utc() > clock) {
                    now = clock = utc();
                    store_.advance(now);
                    c->now = now;
                }
                if (e.kind == "observation" && last_reported_scene &&
                    last_reported_scene->body.at("model_summary") == summary)
                    summary.clear();
                store_.commit(*c, d, summary);
                const auto* reply = std::get_if<Speak>(&d);
                if ((reply && (!reply->goal.empty() || reply->cancel_task)) || std::holds_alternative<TaskProgress>(d))
                    active_tasks_ = store_.active_tasks();
                desk_.command(posture);
                if (std::holds_alternative<Speak>(d) || std::holds_alternative<Revise>(d) ||
                    (std::holds_alternative<TaskProgress>(d) && e.body.at("kind") == "commitment"))
                    speech_generation = generation;
            }
            if (auto reply = std::get_if<Speak>(&d)) {
                if (!reply->goal.empty()) publish(now, "task", reply->goal);
                if (reply->cancel_task) publish(now, "task", "Cancelled task " + std::to_string(reply->cancel_task));
            }
            if (auto task = std::get_if<TaskProgress>(&d); task && task->status != "open") {
                const bool question = e.body.at("kind") == "article_question";
                publish(now, task->status == "blocked" ? "blocked" : question ? "answer" : "completed",
                        question ? e.body.at("goal").get<std::string>() + " " + task->notes :
                                   e.body.at("goal").get<std::string>());
            }
            if (e.kind == "idle_review") {
                const bool waiting = std::holds_alternative<std::monostate>(d);
                quiet_reviews = waiting ? std::min(quiet_reviews + 1, 7) : 0;
                next_review = now + std::min(900, 60 << std::max(0, quiet_reviews - 2));
                if (waiting && quiet_reviews == 1)
                    publish(now, "review", "Camera review can wait for new evidence.");
            }
            if (use_model && e.kind == "transcript" && std::holds_alternative<std::monostate>(d))
                publish(now, "decision", "Chose not to reply to this transcript.");
            if (e.kind == "observation" && !summary.empty()) {
                last_reported_scene = e;
                last_reported_scene->body["model_summary"] = summary;
                publish(e.at, "observation", summary);
            }
            if (auto investigation = std::get_if<Investigate>(&d)) {
                const auto& anchor = e.kind == "idle_review" ? *c->previous : e;
                baseline_photo = {anchor.body.value("frame_key", std::string{}), photo_for(anchor)};
                publish(now, "hypothesis", investigation->hypothesis);
                publish(now, "plan",
                        investigation->task + " Next look in " + std::to_string(investigation->after) +
                            " seconds.");
            }
            if (std::holds_alternative<InspectCamera>(d))
                publish(now, "attention", "Requesting a fresh frame for comparison.");
            if (auto revision = std::get_if<Revise>(&d)) {
                baseline_photo = {};
                publish(now, "result", revision->outcome);
            }
            if (e.kind == "caption") {
                bool eligible = e.body.value("playback_session", std::string{}) == session &&
                                e.body.value("generation", Id{-1}) == generation_.load();
                publish(e.at, eligible ? "speech" : "caption", e.body.at("words"), e.id);
            }
            if (use_model)
                break;
        } while (true);
        if (!model_port_ && now >= last_review + 12) {
            if (!latest || now - latest->at > 5)
                publish(now, "attention", "Waiting for a current frame.");
            last_review = now;
        }
    }
}
} // namespace miranda
