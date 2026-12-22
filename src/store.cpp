#include "thinkbot/robot.hpp"
#include "schema.hpp"
#include <sqlite3.h>
#include <algorithm>
#include <array>
#include <cctype>
#include <sstream>
#include <string_view>
#include <stdexcept>

namespace thinkbot {
namespace {
void check(sqlite3* db, int code) {
    if (code != SQLITE_OK) throw std::runtime_error(sqlite3_errmsg(db));
}
void exec(sqlite3* db, const char* sql) {
    check(db, sqlite3_exec(db, sql, nullptr, nullptr, nullptr));
}
class Transaction {
    sqlite3* db;
public:
    explicit Transaction(sqlite3* db, bool read_only = false) : db(db) {
        exec(db, read_only ? "BEGIN" : "BEGIN IMMEDIATE");
    }
    ~Transaction() { if (!sqlite3_get_autocommit(db)) sqlite3_exec(db, "ROLLBACK", nullptr, nullptr, nullptr); }
    void commit() { exec(db, "COMMIT"); }
};
class Query {
    sqlite3_stmt* stmt = nullptr;
    void bind(int i, Id n) { check(sqlite3_db_handle(stmt), sqlite3_bind_int64(stmt, i, n)); }
    void bind(int i, const std::string& s) {
        check(sqlite3_db_handle(stmt), sqlite3_bind_text(stmt, i, s.data(), static_cast<int>(s.size()), SQLITE_TRANSIENT));
    }
    void bind(int i, std::optional<Id> n) {
        if (n) bind(i, *n);
        else check(sqlite3_db_handle(stmt), sqlite3_bind_null(stmt, i));
    }
public:
    template<class... Args>
    Query(sqlite3* db, const char* sql, const Args&... args) {
        check(db, sqlite3_prepare_v2(db, sql, -1, &stmt, nullptr));
        try {
            [[maybe_unused]] int i = 0;
            (bind(++i, args), ...);
        } catch (...) {
            sqlite3_finalize(stmt);
            throw;
        }
    }
    Query(const Query&) = delete;
    ~Query() { sqlite3_finalize(stmt); }
    bool next() {
        int rc = sqlite3_step(stmt);
        if (rc == SQLITE_ROW) return true;
        if (rc != SQLITE_DONE) throw std::runtime_error(sqlite3_errmsg(sqlite3_db_handle(stmt)));
        return false;
    }
    Id number(int i) const { return sqlite3_column_int64(stmt, i); }
    std::optional<Id> optional(int i) const {
        if (sqlite3_column_type(stmt, i) == SQLITE_NULL) return {};
        return number(i);
    }
    std::string str(int i) const {
        auto p = reinterpret_cast<const char*>(sqlite3_column_text(stmt, i));
        return p ? std::string(p, sqlite3_column_bytes(stmt, i)) : std::string{};
    }
    Event event() const { return {number(0), number(1), str(2), str(3), Json::parse(str(4)), optional(5)}; }
    Json rows() {
        Json result = Json::array();
        while (next()) {
            Json row = Json::object();
            for (int i = 0; i < sqlite3_column_count(stmt); ++i) {
                std::string name = sqlite3_column_name(stmt, i);
                if (sqlite3_column_type(stmt, i) == SQLITE_NULL) row[name] = nullptr;
                else if (sqlite3_column_type(stmt, i) == SQLITE_INTEGER) row[name] = number(i);
                else if (name == "body" || name == "inputs" || name == "args" || name == "pages") row[name] = Json::parse(str(i));
                else row[name] = str(i);
            }
            result.push_back(std::move(row));
        }
        return result;
    }
};
Id scalar(sqlite3* db, const char* sql) {
    Query q(db, sql);
    if (!q.next()) throw std::runtime_error("uninitialized replay database");
    return q.number(0);
}
void require(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}
void bounded(const std::string& value) {
    require(!value.empty() && value.size() <= 4096, "decision text outside allowed bounds");
}
void append_revision(sqlite3* db, Id item, int version, Time at, const std::string& text,
                     const std::vector<Id>& evidence) {
    Query(db, "INSERT INTO revisions VALUES(?,?,?,?)", item, version, at, text).next();
    for (Id id : evidence) Query(db, "INSERT INTO evidence VALUES(?,?,?)", item, version, id).next();
}
void insert_event(sqlite3* db, const std::string& key, Time at, const std::string& kind,
                  const std::string& source, const Json& body, std::optional<Id> intention) {
    Query(db, "INSERT INTO events(key,at,kind,source,body,feature,intention) "
              "VALUES(?,?,?,?,?,NULLIF(?,''),?) ON CONFLICT(key) DO NOTHING",
          key, at, kind, source, body.dump(), body.value("feature", std::string{}), intention).next();
}
void update_item(sqlite3* db, Id item, int version, const std::string& status) {
    Query(db, "UPDATE items SET status=?, version=version+1 WHERE id=? AND version=?", status, item, version).next();
    require(sqlite3_changes(db) == 1, "stale item version");
}
}

Store::Store(const std::string& path, bool inspect_only) {
    try {
        int flags = inspect_only ? SQLITE_OPEN_READONLY : SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE;
        int rc = sqlite3_open_v2(path.c_str(), &db_, flags, nullptr);
        check(db_, rc);
        sqlite3_busy_timeout(db_, 5000);
        exec(db_, "PRAGMA foreign_keys=ON");
        if (!inspect_only) {
            exec(db_, "PRAGMA journal_mode=WAL");
            Transaction tx(db_);
            if (scalar(db_, "PRAGMA user_version") == 0) exec(db_, initial_schema);
            if (scalar(db_, "PRAGMA user_version") == 1) exec(db_, notebook_schema);
            tx.commit();
        }
        const Id version = scalar(db_, "PRAGMA user_version");
        require(version == 2 || (inspect_only && version == 1), "unsupported database schema");
    } catch (...) {
        sqlite3_close(db_);
        throw;
    }
}
Store::~Store() { sqlite3_close(db_); }
void Store::initialize(const std::string& fixture, Time start) {
    Transaction tx(db_);
    Query(db_, "INSERT INTO state(singleton,fixture,now) VALUES(1,?,?) ON CONFLICT DO NOTHING", fixture, start).next();
    Query q(db_, "SELECT fixture FROM state WHERE singleton=1");
    require(q.next() && q.str(0) == fixture, "database belongs to a different replay fixture");
    tx.commit();
}
Time Store::now() const { return scalar(db_, "SELECT now FROM state"); }
bool Store::investigating() const {
    return scalar(db_, "SELECT EXISTS(SELECT 1 FROM items WHERE kind='intention' AND status IN ('open','waiting'))");
}
Json Store::dialogue(Id before) const {
    return Query(db_, "SELECT id,kind,body FROM (SELECT id,kind,body FROM events WHERE id<? "
                      "AND handled=1 AND kind IN ('transcript','caption') ORDER BY id DESC LIMIT 8) ORDER BY id", before).rows();
}
Json Store::recent_investigations() const {
    return Query(db_, "SELECT i.status, i.due, first.text AS task, latest.text AS latest_update FROM items i "
                      "JOIN revisions first ON first.item=i.id AND first.version=1 "
                      "JOIN revisions latest ON latest.item=i.id AND latest.version=i.version "
                      "WHERE i.kind='intention' ORDER BY i.id DESC LIMIT 4").rows();
}
void Store::request_review(Time at) {
    Query(db_, "INSERT INTO events(key,at,kind,source,body) SELECT 'review/'||hex(randomblob(16)),?,"
               "'idle_review','scheduler','{}' WHERE NOT EXISTS "
               "(SELECT 1 FROM events WHERE handled=0 AND kind='idle_review')", at).next();
}
std::string Store::summary(Id trigger) const {
    Query q(db_, "SELECT body FROM events WHERE key=?", "model/"+std::to_string(trigger));
    return q.next() ? Json::parse(q.str(0)).at("text").get<std::string>() : std::string{};
}
void Store::record_playback(Time at, Id caption, const std::string& status) {
    Query(db_, "INSERT INTO events(key,at,kind,source,body,handled) SELECT 'playback/'||id,?,'playback','speaker',?,1 "
               "FROM events WHERE id=? AND kind='caption' ON CONFLICT(key) DO NOTHING",
          at, Json{{"caption_id",caption},{"status",status}}.dump(), caption).next();
}
void Store::record_transcript(Time at, const std::string& text) {
    bounded(text);
    Query(db_, "INSERT INTO events(key,at,kind,source,body) VALUES('mic/'||hex(randomblob(16)),?,'transcript','microphone',?)",
          at, Json{{"text",text}}.dump()).next();
}
void Store::advance(Time t) {
    Query(db_, "UPDATE state SET now=? WHERE now<=?", t, t).next();
    require(sqlite3_changes(db_) == 1, "clock cannot move backwards");
}
void Store::ingest(std::string key, Time at, std::string kind, std::string source, const Json& body) {
    insert_event(db_, key, at, kind, source, body, {});
}
std::optional<Time> Store::next_due() const {
    Query q(db_, "SELECT due FROM items WHERE kind='intention' AND status='open' ORDER BY due LIMIT 1");
    if (q.next()) return q.number(0);
    return {};
}
void Store::activate_due(Time at) {
    Query(db_, "INSERT INTO events(key,at,kind,source,body,intention) "
               "SELECT 'due/'||id,?,'intention_due','scheduler','{}',id FROM items "
               "WHERE kind='intention' AND status='open' AND due<=? ON CONFLICT(key) DO NOTHING", at, at).next();
}

std::optional<Context> Store::context() const {
    Query pending(db_, "SELECT id,at,kind,source,body,intention FROM events WHERE handled=0 AND at<=(SELECT now FROM state) "
                       "ORDER BY CASE kind WHEN 'transcript' THEN 0 WHEN 'idle_review' THEN 2 WHEN 'observation' THEN 2 ELSE 1 END,at,id LIMIT 1");
    if (!pending.next()) return {};
    Context c{now(), scalar(db_, "SELECT revision FROM state"), pending.event(), {}, {}};
    if (c.trigger.kind == "observation") {
        Query prior(db_, "SELECT id,at,kind,source,body,intention FROM events WHERE kind='observation' AND feature=? "
                         "AND handled=1 AND (at,id)<(?,?) ORDER BY at DESC,id DESC LIMIT 1",
                    c.trigger.body.at("feature").get<std::string>(), c.trigger.at, c.trigger.id);
        if (prior.next()) c.previous = prior.event();
    }
    if (c.trigger.kind == "idle_review") {
        Query prior(db_, "SELECT id,at,kind,source,body,intention FROM events WHERE handled=1 "
                         "AND kind IN ('observation','camera_frame') ORDER BY at DESC,id DESC LIMIT 1");
        if (prior.next()) c.previous = prior.event();
    }
    if (c.trigger.intention) {
        Query work(db_, "SELECT i.id,h.id,i.version,h.version,e.event,t.text,b.text FROM items i JOIN items h ON h.id=i.subject "
                        "JOIN revisions t ON t.item=i.id AND t.version=i.version "
                        "JOIN revisions b ON b.item=h.id AND b.version=h.version "
                        "JOIN evidence e ON e.item=i.id AND e.version=1 WHERE i.id=?", *c.trigger.intention);
        require(work.next(), "missing investigation");
        Query anchor(db_, "SELECT id,at,kind,source,body,intention FROM events WHERE id=?", work.number(4));
        require(anchor.next(), "missing baseline");
        c.work = Work{work.number(0), work.number(1), static_cast<int>(work.number(2)),
                      static_cast<int>(work.number(3)), work.str(5), work.str(6), anchor.event()};
    }
    return c;
}
void Store::commit(const Context& c, const Decision& decision, const std::string& summary) {
    Transaction tx(db_);
    Query(db_, "UPDATE state SET revision=revision+1 WHERE revision=? AND now=?", c.revision, c.now).next();
    require(sqlite3_changes(db_) == 1, "obsolete context");
    Query(db_, "UPDATE events SET handled=1 WHERE id=? AND handled=0", c.trigger.id).next();
    require(sqlite3_changes(db_) == 1, "event already consumed");
    Query(db_, "INSERT INTO cycles(at,revision,trigger,inputs) VALUES(?,?,?,?)", c.now, c.revision,
          c.trigger.id, Json(c.input_ids()).dump()).next();
    Id cycle = sqlite3_last_insert_rowid(db_);
    if (!summary.empty()) {
        bounded(summary);
        Query(db_, "INSERT INTO events(key,at,kind,source,body,handled) VALUES(?,?,'model_summary','local.model',?,1)",
              "model/"+std::to_string(c.trigger.id),c.now,Json{{"text",summary},{"evidence_id",c.trigger.id}}.dump()).next();
    }
    if (auto d = std::get_if<Investigate>(&decision)) {
        const bool review = c.trigger.kind == "idle_review";
        require((review || c.trigger.kind == "observation") && c.previous.has_value(), "investigation needs a sensor baseline");
        const Id anchor = review ? c.previous->id : c.trigger.id;
        std::vector<Id> evidence{c.previous->id};
        if (!review) evidence.push_back(c.trigger.id);
        require(d->after > 0 && d->after <= 86400, "invalid investigation deadline");
        bounded(d->task);
        bounded(d->hypothesis);
        exec(db_, "INSERT INTO items(kind,status) VALUES('hypothesis','open')");
        Id hypothesis = sqlite3_last_insert_rowid(db_);
        append_revision(db_, hypothesis, 1, c.now, d->hypothesis, evidence);
        Query(db_, "INSERT INTO items(kind,status,subject,due) VALUES('intention','open',?,?)",
              hypothesis, c.now + d->after).next();
        append_revision(db_, sqlite3_last_insert_rowid(db_), 1, c.now, d->task, {anchor});
    } else if (std::holds_alternative<InspectCamera>(decision)) {
        require(c.trigger.kind == "intention_due" && c.work.has_value(), "camera request needs a due investigation");
        Query(db_, "UPDATE items SET status='waiting' WHERE id=? AND status='open' AND version=?",
              c.work->intention, c.work->intention_version).next();
        require(sqlite3_changes(db_) == 1, "intention already dispatched");
        Query(db_, "INSERT INTO outbox(cycle,kind,args,intention,requested) VALUES(?,'inspect_camera','{}',?,?)",
              cycle, c.work->intention, c.now).next();
    } else if (auto d = std::get_if<Speak>(&decision)) {
        require(c.trigger.kind == "transcript" || c.trigger.kind == "idle_review", "unexpected speech trigger");
        bounded(d->words);
        Query(db_, "INSERT INTO outbox(cycle,kind,args,requested) SELECT ?,'speak',?,? WHERE ? "
                   "OR NOT EXISTS (SELECT 1 FROM outbox WHERE kind='speak' AND requested>?)",
              cycle, Json{{"words", d->words}}.dump(), c.now, int(c.trigger.kind=="transcript"), c.now-120).next();
    } else if (auto d = std::get_if<Revise>(&decision)) {
        require((c.trigger.kind == "camera_frame" || c.trigger.kind == "camera_missing") && c.work,
                "revision needs a camera result");
        bounded(d->hypothesis);
        bounded(d->outcome);
        const auto& w = *c.work;
        update_item(db_, w.hypothesis, w.hypothesis_version, "open");
        append_revision(db_, w.hypothesis, w.hypothesis_version+1, c.now, d->hypothesis, {w.anchor.id, c.trigger.id});
        update_item(db_, w.intention, w.intention_version, "completed");
        append_revision(db_, w.intention, w.intention_version+1, c.now, d->outcome, {c.trigger.id});
        if (d->speech && c.trigger.kind == "camera_frame") {
            bounded(*d->speech);
            Query(db_, "INSERT INTO outbox(cycle,kind,args,requested) SELECT ?,'speak',?,? "
                       "WHERE NOT EXISTS (SELECT 1 FROM outbox WHERE kind='speak' AND requested>?)",
                  cycle, Json{{"words", *d->speech}}.dump(), c.now, c.now-120).next();
        }
    }
    tx.commit();
}
std::vector<Action> Store::pending_actions() const {
    Query q(db_, "SELECT id,kind,args,intention,requested FROM outbox WHERE status='pending' ORDER BY id");
    std::vector<Action> actions;
    while (q.next()) actions.push_back({q.number(0), q.str(1), Json::parse(q.str(2)), q.optional(3), q.number(4)});
    return actions;
}
void Store::finish(const Action& a, Time at, std::string kind, std::string source, const Json& body) {
    require(at <= now() && at >= a.requested, "result outside action interval");
    bool camera = a.kind == "inspect_camera";
    require(camera ? kind == "camera_frame" || kind == "camera_missing" : (kind == "simulated_speech" || kind == "caption"),
            "unexpected action result");
    if (kind == "camera_frame") require(at > a.requested, "stale frame");
    Transaction tx(db_);
    auto key = "action/" + std::to_string(a.id);
    insert_event(db_, key, at, kind, source, body, a.intention);
    Query(db_, "UPDATE outbox SET result=(SELECT id FROM events WHERE key=?),status=? WHERE id=? AND status='pending'",
          key, kind == "camera_missing" ? "failed" : "done", a.id).next();
    require(sqlite3_changes(db_) == 1, "action already finished");
    tx.commit();
}
Json Store::notebook_state() const {
    return Query(db_, "SELECT * FROM notebook_state").rows().at(0);
}
Json Store::unread_page() const {
    return Query(db_, "SELECT id,kind,body FROM events e WHERE kind='web_page' AND NOT EXISTS "
                      "(SELECT 1 FROM memory_links WHERE input=e.id AND stage='reading_note') ORDER BY id LIMIT 1").rows();
}
Json Store::unconsolidated(int limit) const {
    return Query(db_, "SELECT id,kind,source,body FROM events e WHERE handled=1 AND kind IN "
                      "('model_summary','transcript','reading_note','python_result') AND NOT EXISTS "
                      "(SELECT 1 FROM memory_links WHERE input=e.id AND stage='long_term_memory') ORDER BY id LIMIT ?", limit).rows();
}
Json Store::memories(const std::string& cue) const {
    // Prefer memories that match the speaker's words, then use recency to break ties.
    if (cue.empty())
        return Query(db_, "SELECT id,kind,body FROM events WHERE kind='long_term_memory' ORDER BY id DESC LIMIT 4").rows();
    constexpr std::string_view common = " the and are was were for from you your what about that this "
                                        " how why did does have with tell remember please ";
    std::array<std::string,6> terms{};
    std::string words = cue;
    for (char& c : words) {
        auto ch = static_cast<unsigned char>(c);
        if (ch < 128) c = std::isalnum(ch) ? static_cast<char>(std::tolower(ch)) : ' ';
    }
    std::istringstream tokens(words);
    size_t count = 0;
    for (std::string word; count < terms.size() && tokens >> word;) {
        if (word.size() >= 3 && common.find(" "+word+" ") == std::string_view::npos &&
            std::find(terms.begin(),terms.end(),word) == terms.end())
            terms[count++] = std::move(word);
    }
    return Query(db_,
                 "WITH terms(word) AS (VALUES (?),(?),(?),(?),(?),(?)) "
                 "SELECT id,kind,body FROM events e WHERE kind='long_term_memory' ORDER BY "
                 "(SELECT count(*) FROM terms WHERE word<>'' AND instr(lower(e.body),word)>0) DESC,id DESC "
                 "LIMIT 4",
                 terms[0], terms[1], terms[2], terms[3], terms[4], terms[5])
        .rows();
}
Json Store::public_research_history() const {
    auto rows = Query(db_, "SELECT e.body, n.body AS note FROM events e LEFT JOIN memory_links l "
                           "ON l.input=e.id AND l.stage='reading_note' LEFT JOIN events n ON n.id=l.output "
                           "WHERE e.kind='web_page' ORDER BY e.id DESC LIMIT 4")
                    .rows();
    Json history = Json::array();
    for (auto& row : rows) {
        auto& page = row.at("body");
        page.erase("excerpt");
        if (row.at("note").is_string()) {
            auto note = Json::parse(row.at("note").get<std::string>());
            // Only new reading notes generated solely from public page material can shape searches.
            if (note.contains("question")) {
                page["reading_note"] = note.at("text");
                page["follow_up_question"] = note.at("question");
            }
        }
        if (page.contains("links") && page["links"].size() > 4)
            page["links"].erase(page["links"].begin() + 4, page["links"].end());
        history.push_back(std::move(page));
    }
    return {{"sources", history},
            {"recent_interests", Query(db_, "SELECT body FROM events WHERE kind='research_interest' "
                                            "ORDER BY id DESC LIMIT 6")
                                     .rows()}};
}
std::vector<Id> Store::cache_research(Time at, const Json& outcome, bool autonomous) {
    const auto& pages = outcome.at("pages");
    std::vector<Id> ids;
    Transaction tx(db_);
    for (const auto& page : pages) {
        const auto url = page.at("url").get<std::string>();
        Query old(db_,
                  "SELECT body,id FROM events WHERE kind='web_page' AND (feature=? OR key=?) ORDER BY id DESC "
                  "LIMIT 1",
                  url, url);
        if (old.next() && Json::parse(old.str(0)).at("excerpt") == page.at("excerpt")) {
            ids.push_back(old.number(1));
            continue;
        }
        Query(
            db_,
            "INSERT INTO events(key,at,kind,source,feature,body,handled) VALUES('web/'||hex(randomblob(16)),?,"
            "'web_page',?,?,?,1)",
            at, url, url, page.dump())
            .next();
        ids.push_back(sqlite3_last_insert_rowid(db_));
    }
    if (autonomous) {
        Json interest = {{"action", outcome.at("action")}, {"target", outcome.at("target")}, {"sources", ids}};
        if (outcome.contains("error"))
            interest["error"] = outcome.at("error");
        Query(db_,
              "INSERT INTO events(key,at,kind,source,body,handled) VALUES('interest/'||hex(randomblob(16)),?,"
              "'research_interest','local.model',?,1)",
              at, interest.dump())
            .next();
        Query(db_, "UPDATE notebook_state SET fetched_at=?", at).next();
    }
    tx.commit();
    return ids;
}
void Store::save_note(Time at, const std::string& kind, const std::string& note, const Json& sources,
                      const std::optional<std::string>& question) {
    const bool skipped = kind == "long_term_memory" && note.empty();
    if (!skipped) bounded(note);
    require(!sources.empty(), "missing note evidence");
    Transaction tx(db_);
    Json body = {{"text", note}};
    if (kind == "reading_note") {
        const auto& page = sources.at(0).at("body");
        body["url"] = page.at("url");
        body["title"] = page.at("title");
        if (question)
            body["question"] = *question;
    }
    Query(db_, "INSERT INTO events(key,at,kind,source,body,handled) VALUES(?,?,?,'local.model',?,1)",
          kind + "/" + std::to_string(sources.at(0).at("id").get<Id>()), at,
          skipped ? "memory_review" : kind, body.dump())
        .next();
    const Id output = sqlite3_last_insert_rowid(db_);
    for (const auto& input : sources)
        Query(db_, "INSERT INTO memory_links(input,stage,output) VALUES(?,?,?)",input.at("id").get<Id>(),kind,output).next();
    tx.commit();
}
void Store::save_experiment(Time at, const Json& experiment) {
    Query(db_, "INSERT INTO events(key,at,kind,source,body,handled) VALUES('python/'||hex(randomblob(16)),?,"
               "'python_result','python.sandbox',?,1)",at,experiment.dump()).next();
}
std::optional<Event> Store::last_desk_document() const {
    Query q(db_, "SELECT id,at,kind,source,body,intention FROM events "
                 "WHERE kind IN ('web_page','python_result') ORDER BY id DESC LIMIT 1");
    if (q.next()) return q.event();
    return {};
}
Json Store::last_experiment() const {
    Query query(db_, "SELECT body FROM events WHERE kind='python_result' ORDER BY id DESC LIMIT 1");
    return query.next() ? Json::parse(query.str(0)) : Json(nullptr);
}
void Store::save_reflection(const std::string& text) {
    Query(db_, "UPDATE notebook_state SET reflection=?",text).next();
}
Json Store::inspect() const {
    Transaction tx(db_, true);
    Json report = {{"now", now()}, {"events", Query(db_, "SELECT * FROM events ORDER BY id").rows()},
            {"items", Query(db_, "SELECT * FROM items ORDER BY id").rows()},
            {"revisions", Query(db_, "SELECT * FROM revisions ORDER BY item,version").rows()},
            {"evidence", Query(db_, "SELECT * FROM evidence ORDER BY item,version,event").rows()},
            {"cycles", Query(db_, "SELECT * FROM cycles ORDER BY id").rows()},
            {"actions", Query(db_, "SELECT * FROM outbox ORDER BY id").rows()}};
    if (scalar(db_, "PRAGMA user_version") == 2) {
        report["memory_links"] = Query(db_, "SELECT * FROM memory_links ORDER BY output,input").rows();
        report["notebook"] = notebook_state();
    }
    tx.commit();
    return report;
}
}
