#include "miranda/robot.hpp"
#include <algorithm>
#include <stdexcept>

namespace miranda {
std::vector<Id> Context::input_ids() const {
    std::vector<Id> ids{trigger.id};
    if (trigger.kind == "task_step" || trigger.kind == "conversation_review") {
        ids.push_back(trigger.body.at("source_event").get<Id>());
        if (trigger.body.contains("article_id")) ids.push_back(trigger.body.at("article_id").get<Id>());
    }
    if (previous) ids.push_back(previous->id);
    if (work) ids.push_back(work->anchor.id);
    ids.insert(ids.end(),web_sources.begin(),web_sources.end());
    return ids;
}
namespace {
// Device results enter the same durable inbox as external events. A scheduled
// request alone never supplies evidence. Replay speech has no physical effect.
std::optional<Time> dispatch(Store& store, const Camera& camera, Time now) {
    std::optional<Time> next;
    for (const auto& action : store.pending_actions()) {
        if (action.kind == "speak") {
            store.finish(action, now, "simulated_speech", "replay.speaker", action.args);
            continue;
        }
        Time deadline = action.requested + 5;
        auto frame = camera.next_frame(action.requested, deadline);
        Time ready = frame ? frame->at : deadline;
        if (ready > now) {
            if (!next || ready < *next) next = ready;
        } else if (frame) {
            store.finish(action, ready, "camera_frame", "replay.camera", frame->body);
        } else {
            store.finish(action, ready, "camera_missing", "replay.camera", {{"reason", "fresh frame timeout"}});
        }
    }
    return next;
}
}
void replay(Store& store, const Fixture& fixture, Model& model, Time until) {
    store.initialize(fixture.identity, fixture.start);
    Time now = store.now();
    if (until < now || until > fixture.end) throw std::runtime_error("replay cutoff outside remaining timeline");
    auto input = std::lower_bound(fixture.inputs.begin(), fixture.inputs.end(), now,
                                  [](const Input& i, Time t) { return i.at < t; });
    while (true) {
        while (input != fixture.inputs.end() && input->at == now) {
            auto index = input - fixture.inputs.begin();
            store.ingest("input/" + std::to_string(index), now, input->kind,
                         input->kind == "transcript" ? "replay.human" : "replay.vision", input->body);
            ++input;
        }
        store.activate_due(now);
        auto ready = dispatch(store, fixture, now);
        while (auto snapshot = store.context()) {
            Decision decision = model.decide(*snapshot);
            store.commit(*snapshot, decision);
            ready = dispatch(store, fixture, now);
        }
        if (now == until) return;
        Time next = until;
        if (input != fixture.inputs.end()) next = std::min(next, input->at);
        if (auto due = store.next_due()) next = std::min(next, *due);
        if (ready) next = std::min(next, *ready);
        if (next <= now) throw std::runtime_error("unresolved overdue work");
        store.advance(next);
        now = next;
    }
}
}
