#pragma once
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <variant>
#include <utility>
#include <vector>
#include <nlohmann/json.hpp>

struct sqlite3;
namespace miranda {
using Json = nlohmann::json;
using Time = std::int64_t;
using Id = std::int64_t;

struct Event {
    Id id;
    Time at;
    std::string kind, source;
    Json body;
    std::optional<Id> intention;
};
struct Work {
    Id intention, hypothesis;
    int intention_version, hypothesis_version;
    std::string task, belief;
    Event anchor;
};
struct Context {
    Time now;
    Id revision;
    Event trigger;
    std::optional<Event> previous;
    std::optional<Work> work;
    std::vector<Id> web_sources{};
    std::vector<Id> input_ids() const;
};
struct Investigate { std::string hypothesis, task; Time after; };
struct Revise { std::string hypothesis, outcome; std::optional<std::string> speech = {}; };
struct InspectCamera {};
struct Speak {
    std::string words;
    std::string goal{}, file{};
    Id cancel_task = 0;
    std::string follow_up = "done";
};
struct ConversationNote {
    std::string note, speech;
    bool revisit;
};
struct TaskProgress {
    std::string status, notes, file_version;
    Id next_offset = 0;
};
using Decision = std::variant<std::monostate, Investigate, Revise, InspectCamera, Speak, TaskProgress, ConversationNote>;

struct Model {
    virtual ~Model() = default;
    virtual Decision decide(const Context&) = 0;
};
struct Action {
    Id id;
    std::string kind;
    Json args;
    std::optional<Id> intention;
    Time requested;
};
struct Reading { Time at; Json body; };
struct Camera {
    virtual ~Camera() = default;
    virtual std::optional<Reading> next_frame(Time after, Time deadline) const = 0;
};

class Store {
    sqlite3* db_ = nullptr;
public:
    explicit Store(const std::string& path, bool inspect_only = false);
    ~Store();
    Store(const Store&) = delete;
    Store& operator=(const Store&) = delete;
    void initialize(const std::string& fixture, Time start);
    Time now() const;
    bool investigating() const;
    Json dialogue(Id before) const;
    Json recent_investigations() const;
    Json recent_thoughts() const;
    Json recent_tasks() const;
    std::vector<std::pair<Id, std::string>> active_tasks() const;
    Json tasks() const;
    void activate_task(Time now);
    void request_review(Time at);
    std::string summary(Id trigger) const;
    void record_playback(Time at, Id caption, const std::string& status);
    void record_transcript(Time at, const std::string& text);
    void advance(Time now);
    void ingest(std::string key, Time at, std::string kind, std::string source, const Json& body);
    std::optional<Time> next_due() const;
    void activate_due(Time now);
    std::optional<Context> context(bool allow_tasks = true) const;
    void commit(const Context&, const Decision&, const std::string& summary = {});
    std::vector<Action> pending_actions() const;
    void finish(const Action&, Time at, std::string kind, std::string source, const Json& body);
    Json inspect() const;
    Json notebook_state() const;
    Json unread_page() const;
    Json unconsolidated(int limit) const;
    Json memories(const std::string& cue = {}) const;
    std::vector<Id> cache_research(Time at, const Json& outcome, bool autonomous, std::optional<Id> task_step = {});
    Json task_research(Id step, std::vector<Id>& sources) const;
    Json public_research_history() const;
    void save_note(Time at, const std::string& kind, const std::string& note, const Json& sources,
                   const std::optional<std::string>& question = {});
    void save_experiment(Time at, const Json& experiment);
    std::optional<Event> last_desk_document() const;
    Json last_experiment() const;
    void save_reflection(const std::string& text);
};

struct Input { Time at; std::string kind; Json body; };
struct Fixture : Camera {
    std::string identity;
    Time start, end;
    Json script;
    std::vector<Input> inputs;
    std::vector<Reading> frames;
    static Fixture load(const std::filesystem::path&);
    std::optional<Reading> next_frame(Time after, Time deadline) const override;
};
class ScriptedModel : public Model {
    Json script_;
public:
    explicit ScriptedModel(Json script);
    Decision decide(const Context&) override;
};

// Drive the same durable executive to a chosen virtual UTC deadline.
void replay(Store&, const Fixture&, Model&, Time until);
}
