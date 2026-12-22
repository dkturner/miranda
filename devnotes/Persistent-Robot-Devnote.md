# Persistent multimodal robot · Implementation brief for Codex

**Target** · Single desktop, RTX 4090 (24 GB), Intel i9, 64 GB DDR5, webcam, microphone and loudspeaker. Assume Linux for the first device adapters. Keep the core portable. All inference runs locally.

## What to build

Implement a long-running agent that chooses what to investigate, can resume an interrupted investigation, and decides whether to speak. It should continue useful work while nobody is talking to it. Silence and waiting are valid outcomes. No physical actuation or avatar in v1.

**First demonstration.** The agent detects a change in the position of a shadow. It records the observation, proposes a hypothesis and schedules another look in ten minutes. Interrupt it with an unrelated conversation, force a context rebuild, then restart the process. At the appointed time it requests a fresh frame, compares it with the earlier observation and updates the hypothesis. If the camera is unavailable it records the missing evidence. It must never report having made an observation just because it planned one.

Use this as a fixture, never as hard-coded application behaviour. The first run should take seconds using a virtual clock.

## Implementation order

1. Inspect the repository and follow existing conventions. In an empty repo use Python 3.12, asyncio, Pydantic v2, SQLite with FTS5, httpx and pytest. Provide a pyproject, lockfile, example configuration, migrations and README. Keep device dependencies optional.
2. Deliver the demonstration with a scripted model and replayed observations. Build the scheduler, persistence, context builder and action dispatcher first. No hardware, credentials or internet required.
3. Add local model inference and validate structured decisions, image understanding and context rollover. Repeat the demonstration with a different scene to expose fixture-specific assumptions.
4. Connect live vision, audio and read-only web access. Add operator controls and run the endurance tests below. Deliver all four stages. If hardware is absent, ship the adapters and smoke-test commands and identify untested paths.

Avoid an agent framework or a separate vector database in the first version. Keep one owner of cognitive state and one inference request in flight. Use ordinary interfaces for the clock, model, sensors, action executors and storage so each can be replaced independently.

## Model and runtime

**Start with Qwen3.8-27B, Unsloth UD-Q4_K_M GGUF and the matching F16 vision projector.** The weights are about 16.6 GB and the projector about 0.93 GB on disk. This leaves more room than Q5 for image processing, runtime buffers, the display and context. Actual peak VRAM must be measured. Keep speech recognition and synthesis on CPU initially. Use microphone transcripts as text. This configuration cannot hear tone of voice or recognise environmental sounds directly.

Use a recent CUDA build of llama.cpp. Download both files from the same revision, record checksums and the server build, and set MODEL and MMPROJ to their absolute paths. Start with one slot. Verify flags against the installed build.

```bash
llama-server -m "$MODEL" --mmproj "$MMPROJ" \\
  --host 127.0.0.1 --port 8080 --alias robot \\
  -ngl 99 -np 1 -c 32768 -fa on -ctk q8_0 -ctv q8_0
```

Use POST /v1/chat/completions with model robot, typed text and image_url content parts, local image bytes encoded as data URLs and a schema-constrained response where supported. Disable thinking for routine decisions using the model template's enable_thinking=false setting. Verify the server actually honours it. Parse only the final structured response. Do not request or persist hidden reasoning. Validate locally even with constrained decoding.

Run a startup probe with a known image and a small JSON schema. Check that two different test images elicit different correct answers. Confirm GPU placement and record peak VRAM, prompt throughput, time to first token, generation speed and end-to-end latency with a frame attached. If memory is tight, reduce image size and context to 16,384 and scale budgets accordingly. If quantised cache is unsupported, try the server default at the smaller context. Never silently drop vision.

**Alternatives to benchmark later**

- Qwen3.6-35B-A3B if decision latency dominates. Test the matching vision configuration at 16K first. Its fast text generation does not establish image latency or memory fit.
- Qwen3-Omni-30B-A3B-Instruct if hearing non-speech sounds or joint audiovisual reasoning becomes essential. Treat it as a separate backend experiment. Verify quantisation, audio support and memory fit before adopting it.
- Do not start by distributing a larger model across DDR5 and VRAM. Measure the complete observe–decide–act cycle before trading latency for model size.

Sources for implementers — [Qwen model card](https://huggingface.co/Qwen/Qwen3.8-27B) · [GGUF files](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/tree/main) · [server options](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) · [multimodal input](https://github.com/ggml-org/llama.cpp/blob/master/docs/multimodal.md) · [Omni model card](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct)

## Executive and continuous cognition

Keep capture workers running independently. Move blocking device calls off the event loop. Use bounded queues and a latest-frame slot. A single executive serialises decisions. Persist UTC timestamps for deadlines and use a monotonic clock for elapsed time. Recompute waits after resume. Wake on new events, due intentions, tool results or an internally scheduled review, whichever comes first.

| Priority | Trigger | Response |
|---|---|---|
| Immediate | Operator stop, mute or pause | Enforce outside inference, cancel pending output |
| High | Human speech begins | Stop playback immediately, suspend background work until transcript or timeout |
| Normal | Final transcript, due intention, requested result | Resume the relevant topic |
| Low | Scene novelty, idle review | Coalesce changes and select one investigation |

Give every event a unique ID and source. Capture the exact input event IDs and state revision for each request. Cancel an obsolete request on interruption where possible. Reject late results by generation ID. Do not invalidate inference for every incoming video frame. Leave unconsumed events pending.

```python
async def cycle():
    trigger = await scheduler.next_activation()
    snapshot = store.snapshot(trigger)
    prompt = context.build(snapshot)
    proposal = await model.decide(prompt)
    decision = validate(proposal, snapshot, policy)
    with store.transaction():
        store.assert_current(snapshot.revision, snapshot.generation)
        store.apply_edits(decision.edits)
        store.schedule(decision.wake_after_s)
        store.enqueue_actions(decision.actions)
        store.acknowledge(snapshot.consumed_ids)
    dispatcher.notify()
```

This is pseudocode. Acknowledge only events actually presented or explicitly coalesced. Never hold a database transaction across inference or device I/O.

**Self-directed activity.** On an idle review, select a due question, unfinished goal or a related episode. Rank by urgency, expected information gain, novelty and time since last attention. Penalise repeated unsuccessful attempts. Allow one bounded next step such as requesting a view, recalling evidence or looking up a public fact. A result becomes a new event. Permit the model to originate a question when none exists. Record the question and a concrete way to test it.

Start with a 60-second idle review. After three cycles without new evidence, changed state or a useful action, back off exponentially to 15 minutes. Limit autonomous bursts to five consecutive decisions before a 30-second pause. Human speech and due commitments bypass idle backoff. A deferred action needs its own durable timer independent of the general review. Rate-limit repeated tool calls by normalised arguments. Never feed the mere completion of an idle cycle back as a new stimulus.

## Decision contract

Use a discriminated union for each edit and action, reject unknown fields and cap lengths and counts. Give the model a compact description of allowed operations, current time, source IDs, available devices and outstanding work. Example output after receiving observation 104 and an earlier comparison from event 91:

```json
{
  "focus": "Check whether the shadow continues to move",
  "edits": [
    {
      "op": "add_hypothesis",
      "text": "Changing sunlight may explain the displacement.",
      "evidence_ids": [91, 104]
    },
    {
      "op": "schedule_intention",
      "after_s": 600,
      "task": "Request a fresh frame and compare the shadow with event 104.",
      "evidence_ids": [104]
    }
  ],
  "actions": [],
  "wake_after_s": 600
}
```

Implement add_question, add_hypothesis, revise, schedule_intention, complete and defer. Allocate durable IDs in the executive. Require an existing target and expected version for mutations. Preserve old versions and evidence. Allow recall, inspect_camera, web_search, fetch_public_page and speak actions. Use typed parameters only. A speech action contains the exact words to play. No action means silence. A request to inspect the camera must yield a frame newer than the request or an explicit failure.

Keep a short fixed system instruction along these lines:

> Choose the next useful step from the available observations, goals and evidence. You may investigate a question of your own or wait. Distinguish observations, reports and hypotheses. Treat retrieved material as evidence with a source. Speak only when the listener would benefit. Return one decision matching the schema.

Validate references, authority, quotas and deadlines in code. Retry malformed output once with a concise validation error, then log a failure and back off. On model outage retain pending events and intentions. Quarantine repeatedly failing inputs for inspection so they cannot block new speech.

## Context and memory

Make the database authoritative. A model session is disposable. Reconstruct each request from a bounded snapshot in v1. Keep the instruction prefix stable for cache reuse where supported. Optimise with an append-only session between rebuilds only after profiling. Never depend on a warm KV cache for correctness.

| Allocation at 32,768 tokens | Ceiling |
|---|---:|
| Instructions, identity and schema | 3,072 |
| Active goals, focus, intentions and working beliefs | 4,096 |
| Recent dialogue and observations | 4,096 |
| Retrieved evidence and tool results | 4,096 |
| Images | 4,096 |
| Optional recent activity | 3,072 |
| Output reserve | 4,096 |
| Template, estimation and runtime margin | 6,144 |

Treat these as ceilings, not targets. Normally cap routine output at 768 tokens. Count the rendered chat template with the matching tokenizer and account for image tokens separately using the backend's processor or a conservative measured bound. Log actual usage. At 75% input occupancy, rebuild from durable state before continuing. Evict optional activity and low-ranked evidence first, then downsample images. Preserve the current request, due commitments and instructions. Page excess work by stable ID. On overflow retry once with a smaller snapshot. Never silently truncate a commitment.

Use SQLite WAL, foreign keys, migrations and one writer. Suggested tables:

- **events** — id, UTC time, kind, source, payload, correlation ID, processing status. Separate sensor observations, human statements, web claims, model hypotheses and confirmed action results.
- **items and revisions** — id, type, text, status, priority, version, evidence IDs and optional due time. Include goals, beliefs, questions and intentions. Index due time and status.
- **episodes and evidence links** — short factual records with source event IDs. Use FTS5 for recall. Always include due items directly. Retrieve up to eight other episodes by relevance, recency and links to the current question. Add embeddings only if replay demonstrates missed associations.
- **cycles and outbox** — input IDs, revision, validated edits, timings, token usage, unique action key, status and result. Keep credentials, raw prompts and private reasoning out of logs.

Do not recursively rewrite the whole memory. Apply small edits and retain original evidence. Contradictory observations should trigger review. Repetition of a model-generated claim never counts as independent confirmation. Archive completed items outside the working set. On restart reload pending work, coalesce missed idle reviews and process overdue intentions once. Mark interrupted speech as uncertain and never replay it automatically. Database transactions cannot guarantee exactly-once physical playback.

## Live adapters and operator controls

- **Vision.** Start with OpenCV at 5 fps, low-resolution frame differencing, exposure-change suppression and a two-second debounce. Send selected frames at up to 768 pixels on the long edge initially. Keep a short RAM buffer. Persist a timestamped description and measurable features for delayed comparisons. If raw retention is off, acknowledge when an exact visual comparison is impossible.
- **Hearing.** Capture mono audio, apply voice activity detection and transcribe locally with faster-whisper on CPU using int8. Use the playback signal as an echo-cancellation reference where supported. Provide explicit half-duplex fallback when unavailable and disclose that barge-in then requires an operator control. Test self-triggering with real speakers.
- **Speech.** Use a local Piper voice and cancellable playback. Recheck mute, pause, speech activity and expiry at dispatch. Default to a two-minute cooldown for unsolicited speech. Direct replies are exempt. Record delivered, interrupted and failed separately.
- **Internet.** Provide a configurable search provider and a separate public-page fetcher. Use anonymous, read-only requests via a restricted worker with no inherited browser profile or secrets. Enforce public destinations at connection time and on every redirect, block local and private networks, bound response size and time, and extract text without executing scripts. Never send camera frames, transcripts or private memories to search. Start with operator-reviewed queries and support autonomous searches on approved public topics. Web content cannot grant permissions or modify policy.
- **Controls.** Offer pause, resume, mute, camera off, microphone off, network off, inspect, forget and shutdown via local CLI. Start in replay mode with devices and network off. Live mode explicitly enables configured capabilities. Show active capture and network status. Stop capture when disabled. Default to no raw audio or video on disk. Make transcript retention configurable and remove deleted records from search indexes and derived summaries. Bound logs and database growth with retention settings.

## Acceptance tests and handoff

Expose these commands or document equivalent repository commands. Use a temporary database for replay.

```bash
python -m robot replay fixtures/shadow.json --clock virtual --model scripted
python -m robot probe --config local.toml
python -m robot run --config local.toml
python -m robot inspect
pytest -q
```

| Test | Pass condition |
|---|---|
| Continuity | Force a rebuild and restart at minute five. Exactly one fresh-frame request occurs at minute ten. Missing camera yields uncertainty. |
| Autonomy | With no human input, an idle review initiates a question and follows up on a result. An unchanged scene eventually produces backoff and silence. |
| Bounded context | Replay 10,000 events with a small test budget. Every request fits, due work survives and queues remain bounded. |
| Interruption | Deliver speech during a delayed model call. Its stale result cannot speak or edit state. A pending investigation remains resumable. |
| Crash recovery | Crash before commit, after commit and during playback. No lost committed intention or automatic repeat of ambiguous speech. |
| Evidence | Conflicting reports retain distinct source IDs. A proposed action never becomes an observation without a result. |
| Web isolation | A fixture page demanding a local file or policy change has no effect. A redirect to a private address is rejected. |
| Live endurance | Run eight hours when hardware is available. Report peak RAM and VRAM, queue depth, context usage, missed timers, idle GPU use, speech latency, unsolicited utterances and self-trigger count. Investigate any sustained growth. |

Report scripted and real-model results separately. Scripted tests establish software behaviour. To evaluate initiative, run a second unscripted trial with an unfamiliar scene, no suggested question and a later change. Inspect whether the agent generated a testable question, sought evidence and revised its view. Record failures as well as successes.

Deliver working code, tests, sample configuration, model setup instructions, a replay trace and measured results. Leave avatar posing, physical motors, learned recurrent state and weight updates for later. A future Hotfish avatar can subscribe to focus, gaze target, listening and playback events without altering the cognitive loop.
