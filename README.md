# Miranda

Miranda pairs a persistent C++20 thinking service with a Python 3.14 desktop app. Hotfish renders Miranda and the angled workstation from `app/assets/desktop.blend`. In the desktop viewer, the local model can choose to pull the chair out and sit, stay where she is, or stand and push it back in. You can also ask her to take a seat or stand up. The curved monitor shows search results while she selects a source, excerpts while she reads, and source code and output when she runs a Python experiment. On startup the monitor reopens the most recently saved page or Python run. With no saved work it shows a notebook entry or desk status. Longer programs cycle across the display. A live activity feed follows her observations, hypotheses, commitments and results. Her chosen words appear as large captions below the avatar. The lower-right inset shows the last RGB frame processed by the service and its capture time.

## Build and launch Miranda

Use CMake 3.24+, C and C++20 compilers, and Python 3.14 with its development headers for the viewer. From the checkout:

```sh
conda activate 3.14
cmake -S . -B build
cmake --build build --parallel
python -m app
```

CMake looks for SQLite, nlohmann/json, libxml2, libpng, libcurl and pybind11. It also searches the Conda base prefix when available. Missing libraries are built from pinned, hash-verified upstream sources. The first such configure needs network access. Standard CMake package hints and `FETCHCONTENT_SOURCE_DIR_<NAME>` work with local installations and offline source trees.

For the viewer, CMake reuses a local `llama-server` from the build directory or PATH. To select a specific installation, configure with `-DMIRANDA_LLAMA_SERVER=/path/to/llama-server`. If none is found, the viewer build compiles a pinned llama.cpp server with multimodal support. CUDA is selected when a CUDA compiler is detected. Use `-DGGML_CUDA=OFF` for a CPU build. The app reads the configured executable location alongside its Python module. `--llama-server` and `LLAMA_SERVER` override it at launch. For an alternate build directory, set `MIRANDA_BUILD_DIR` before launching the app.

## Skeletal controller training

Run `python -m training` in the 3.14 environment to train the [simple walker](training/simple/README.md) and watch the live policy. Training progresses from a fixed IK gait to closed-loop walking and then randomized recovery. Use `python -m training watch` for whole-body imitation or `python -m training --shared` for the eight-skill PPO dashboard. [Training and checkpoint options](training/README.md)

## Shared files

Click the folder icon at the bottom right of Miranda’s 3D view to open her shared folder in the desktop file manager. Drag files between this window and your desktop in either direction. The folder defaults to `~/.local/share/miranda/files` and honors `XDG_DATA_HOME`. Pass `--files-dir PATH` to use another folder in the viewer or headless service.

You can ask Miranda to list the folder, read a named file, or describe an image. She can inspect the same files during quiet reflection. Her local model can browse subfolders and request text or binary data by offset. Common images receive a visual preview. When Python experiments are enabled, `/shared` provides read-only access for format-specific analysis.

## Live webcam, conversation and voice

This workspace has the models, speech packages and CUDA llama.cpp binary configured. Start the desktop app in live mode:

```sh
conda run --no-capture-output -n 3.14 python -m app --live
```

Miranda opens `/dev/video0`, listens to the desktop’s default microphone and speaks through the default ALSA output. GStreamer normalizes webcam frames to 320×180 RGB at 5 fps and microphone input to 16 kHz mono PCM. The camera reconnects after a disconnect and keeps the last complete frame visible. Pass `--camera /dev/video2` to select another device or `--camera simulated` to use calibration bars. With no flags, the original simulated camera and brightness policy run offline with audio disabled.

In live mode, small uniform exposure shifts are ignored. Miranda can leave a camera observation empty when the scene is unchanged. Only new descriptions appear in Activity and enter her notebook.

A native C++ worker sends selected frames and final transcripts to one llama.cpp slot on loopback. The model can summarize a scene, schedule a follow-up, compare a new frame or choose a spoken reply. Requests include recent conversation or investigation evidence as appropriate. Output is constrained to JSON and validated before committing a decision. Speech onset interrupts background inference. If the model goes offline, the service keeps the input pending and backs off between attempts.

On hearing a question, Miranda can answer immediately and leave herself a conversation to revisit. During quiet time she can write a first-person note in Activity, reconsider it on a later pass, or speak a correction, answer or follow-up question. Each pass sees her first reply, earlier notes and the latest conversation. Pending reflections survive a restart. A thread gets up to five passes, with increasing waits between them. A greeting or a settled question can end with the first reply. Notes and speech have no per-field character limit. Complete decisions share a 2,048-token generation budget, and longer spoken captions appear phrase by phrase. Use Page Up and Page Down to read through Activity. End returns to the latest entry.

In live mode the first scene can prompt a self-directed review, even in a completely still room. The service gives the model its most recent observation, recent dialogue and four recent investigations. It can wait, offer a timely comment, or choose a hypothesis, a camera check and a delay of 2–900 seconds. The SQLite intention survives a restart. The service keeps the chosen baseline frame in RAM for comparison with the fresh frame. After restart it supplies the surviving measurements and descriptions. Camera reviews normally run a minute apart and back off to 15 minutes after repeated waits. The notebook keeps working between camera reviews.

Silero detects speech before the executive pauses background work. Capture keeps up to two seconds of preceding audio in memory so Whisper receives quiet opening words, and allows a short pause within a question. A new finalized transcript interrupts obsolete inference. Activity reports when a spoken reply is muted, expires, or fails. If lip alignment fails for a phrase, its audio still plays.

Whisper transcribes English on CPU. Miranda speaks locally at 48 kHz using Cloudy’s Caramel-2 and its built-in female voice. Use `--voice caramel-2-male` to select the other preset. For speech without a window, run `python -m app --headless --speaker`. The app loads Caramel-2 first. When speech uses CUDA, the managed llama.cpp server targets 3 GiB of free GPU memory for synthesis and rendering. An explicit `LLAMA_ARG_FIT_TARGET` overrides that default in MiB. If GPU memory runs out, Caramel-2 moves to CPU, retries the current phrase, and stays on CPU for the session. [Caramel-2 weights](https://huggingface.co/naklecha/caramel-2) · [PyTorch runtime](https://huggingface.co/axiomofmind/Caramel-2-Pytorch)

With speaker output enabled, the viewer blends Miranda’s 15 mouth shapes against the audio device’s playback clock. PocketSphinx aligns each synthesized English phrase locally, using acoustic phone recognition for words outside its dictionary. Caramel-2 and Piper share this path.

Miranda listens while preparing a reply and while Whisper transcribes the previous utterance. She suppresses microphone input during audible playback and for 400 ms afterward to avoid hearing her own voice. Press **M** to interrupt and mute the speaker, and **M** again to unmute. The activity feed reports when microphone samples arrive, when the stream stalls or disconnects, and when capture reconnects. Live mode follows the input selected in Ubuntu **Settings → Sound → Input**. To pin a microphone for one launch, pass `--mic-source NAME` with a source name from `pactl list short sources`. Closing the viewer stops capture, playback, the C++ service and any model server the app launched.

Raw audio and images stay in memory. SQLite stores finalized transcripts, model summaries, evidence, captions and playback outcomes under `$XDG_STATE_HOME/miranda` (default `~/.local/state/miranda`). Use `--db :memory:` for a session with no saved history, or `--db PATH` for a particular database. A caption recovered after a restart is displayed without automatic physical playback.

When upgrading an installation that used the previous project name, close the app and rename its directories under both `XDG_STATE_HOME` and `XDG_DATA_HOME` to `miranda` before the first launch. Installations using explicit `--db` and `--files-dir` paths can keep using those paths.

### Awake work, sleep and internet reading

Miranda keeps a persistent task list. When she accepts a document review, the service saves the goal and shared filename with the spoken acknowledgment. It reads the file a page at a time, saves its place and working notes, and speaks the result. A missing or changed file produces a spoken explanation. Ask “What are you working on?” to hear about recent tasks, or ask her to cancel an open task. To see the full list, including saved findings, run `./build/miranda tasks PATH_TO_DATABASE`.

With a local model enabled, the C++ service uses quiet time to read and reflect. Speech and scheduled camera checks can interrupt sleep. Routine camera changes are captured during sleep and reviewed after waking. The activity feed shows the title and the model’s reading note, its public reflections, and when it enters and leaves sleep. Reading notes do not go to the speaker.

Public web research is on by default with a local model. Each newly retrieved article creates a reading task. Saving its reading note completes that task. When Miranda has a question about the article, she queues it alongside her other goals. She consults the original excerpt and can request a focused web search for more evidence. Activity shows the answer or the reason the question remains unresolved. Pages fetched to answer a question also get reading tasks. Each question gets one search round. The next independent round of browsing can generate new questions.

Her recent research interests, public reading notes, findings and links inform the next choice of topic. The first independent browsing round can start within a few seconds of startup. Subsequent independent rounds are spaced at least 90 seconds apart. Conversation can interrupt research, and saved tasks resume across restarts.

For a spoken request such as “Look up Project Gutenberg” or “Read https://example.org/”, Miranda can acknowledge the request first, then look it up and speak again with what she found. A new confirmed turn supersedes a pending conversational lookup. The activity feed shows the search terms and opened sources. The local model chooses results from Mwmbl’s key-free web search API, with Bing’s RSS search as a fallback. Limits, coverage and site availability vary. [Mwmbl search API](https://developer.mwmbl.org/)

The reader uses anonymous HTTP(S) GETs, checks the destination address at each connection, and follows up to four redirects. It extracts text from public HTML, plain text, Markdown and JSON, retaining the final URL and an excerpt of up to 10,000 bytes. Each download has a 3 MiB size limit and a 12-second deadline. Sites that require login, browser JavaScript or unsupported file formats can be unreadable. The autonomous search planner receives only public research history. For spoken requests the planner can also use the current utterance to formulate public search terms. Miranda can discuss her saved interests and follow-up questions from the local notebook. The Python experiment sandbox remains offline.

By default, six new experiences make a batch eligible for sleep. After each completed batch Miranda spends at least a minute awake before reviewing another. The local model can keep a durable memory or finish the review without a note. SQLite retains the original evidence and records which inputs were reviewed. Interrupted batches remain eligible, with a retry delay that starts at four seconds and grows to a minute after repeated interruptions. Later conversation retrieves up to four stored memories ranked by matching words and recency. Each saved reading, follow-up question and consolidated memory survives a restart.

To run continuously without a desktop window or capture devices, use the headless launcher. Add `--live` for the usual camera and audio devices. The worker runs for the lifetime of the process. Ctrl+C stops it. Use the same mode and database on restart to resume its notebook.

```sh
conda run --no-capture-output -n 3.14 python -m app --headless
```

Use `--no-internet` to work with cached reading and local experience, or `--sleep-batch 2` to observe a short sleep cycle. The offline calibration demo and probe keep public network access off. To inspect stored notes, source URLs and their links, run `./build/miranda inspect PATH_TO_DB`.

### Miranda’s Python sandbox

During a quiet reflection Miranda can choose to write a short Python 3.14 program, request packages by name, and inspect its output. Her activity feed shows the purpose and result. SQLite keeps the program, requested packages, exit status and bounded output under `python_result`. Subsequent reflections, conversation and sleep can use the result. Speech or higher-priority camera work interrupts an experiment. There is a 45-second cooldown between attempts.

Model-backed desktop and headless sessions probe the sandbox at startup. Use `--python-sandbox` to require a successful probe or `--no-python-sandbox` to switch it off. The runner uses the Linux system’s Python 3.14, Bubblewrap with unprivileged namespaces, and libseccomp. A fresh filesystem and network namespace, a syscall allowlist, and read-only runtime mounts isolate each experiment. The process receives the program and package choices. The repository, home directory, database and capture devices stay outside. Each run has 15 seconds of wall time, 10 seconds of CPU time, a 768 MiB address-space limit and 192 MiB of temporary storage. [Bubblewrap](https://github.com/containers/bubblewrap)

Miranda can install up to four requested packages per run. Pip resolves their dependencies offline from compatible wheels in `build/sandbox-wheels`. Installed packages and scratch files last for that run. This checkout has NumPy, more-itertools and uncertainties ready. Populate or extend the collection from the 3.14 environment before launching the app, or point `--wheelhouse PATH` at an existing collection. [pip download](https://pip.pypa.io/en/stable/cli/pip_download/)

```sh
python -m pip download --only-binary=:all: --dest build/sandbox-wheels numpy more-itertools uncertainties
python -m app --headless --python-sandbox
```

### Set up another machine

Install the host GStreamer tools and plugins for V4L2, audio capture and video decoding, and PortAudio’s shared library (`libportaudio2` on Debian and Ubuntu). Bubblewrap and libseccomp are needed for the optional Linux Python sandbox. After configuring and building Miranda, provision live mode with:

```sh
cmake --build build --target miranda-live-deps
python -m app --probe
python -m app --live
```

This explicit target verifies or downloads the models, installs the viewer and audio Python packages into the configured interpreter, and fills the sandbox wheelhouse. Each part can be run independently with `miranda-models`, `miranda-python-packages` or `miranda-sandbox-wheels`. If Hotfish is distributed as a local wheel, set `PIP_FIND_LINKS` to its wheel directory.

The preparation script downloads and verifies pinned model files under the ignored `build/` directory. Allow about 20 GB for the 27B GGUF, matching F16 projector, English Whisper model and Caramel-2 voice files. Previously installed packages under `build/audio-packages` are also supported. Runtime inference uses local files. The managed llama.cpp process binds to an ephemeral loopback port, uses a 16,384-token context and Q8 KV cache. [Model files](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/tree/4af51b3542f775b0a8e4b310bfb3f17e01c306c9) · [faster-whisper](https://github.com/SYSTRAN/faster-whisper)

To use an existing local vision server, run `python -m app --live --model-port 8080 --alias robot`. To launch another GGUF, provide both `--model PATH` and `--mmproj PATH`. For a webcam and model without audio, use `--camera /dev/video0 --model-port 8080`. The `--mic`, `--speaker`, `--whisper` and `--voice` flags select individual audio capabilities and local model files. Existing Piper `.onnx` voice paths also work when the optional `piper-tts` package is installed.

## Tests and offline replay

```sh
ctest --test-dir build --output-on-failure
python -m app --frames 8 --db /tmp/miranda-viewer-smoke.sqlite
./build/miranda replay fixtures/shadow.json
```

The standalone C++ replay utility exercises the original [implementation brief](devnotes/Persistent-Robot-Devnote.md) with a scripted model and virtual clock. To build just the library and diagnostics without the Python viewer bindings, configure with `-DMIRANDA_BUILD_VIEWER=OFF`.

Replay uses a temporary SQLite database by default and writes a JSON trace to stdout. To reproduce a restart, begin with a new database path and run these as separate processes. The cutoff is inclusive and measured in seconds from the fixture start.

```sh
./build/miranda replay fixtures/shadow.json --db shadow.sqlite --until 300
./build/miranda inspect shadow.sqlite
./build/miranda replay fixtures/shadow.json --db shadow.sqlite --until 605
./build/miranda replay fixtures/shadow.json --db shadow.sqlite
```

| Virtual second | Shadow replay trace |
| ---: | --- |
| 0 | The replay sensor measures the shadow edge at 22 px. |
| 5 | A second reading of 28 px prompts a sunlight hypothesis and a comparison due in 600 seconds. |
| 180 | A dinner question receives a simulated spoken reply. |
| 300 | At the restart checkpoint the investigation is still open. |
| 605 | One camera request is pending. Its result field is empty. |
| 606 | A fresh frame measures 46 px. The executive links it to the 28 px baseline, revises the hypothesis and completes the intention. The cause remains uncertain. |

The supplied frame at second 605 is deliberately stale for this request. To exercise camera loss, copy the fixture, set its `camera` array to `[]` and run it with a new database. At second 610 the request times out and records missing evidence. A second supplied scene, `./build/miranda replay fixtures/lamp.json`, checks an unchanged light level without human input.

## How the replay works

- The [executive](src/executive.cpp) schedules virtual time, processes transcripts before other pending events at the same tick, and dispatches committed actions. Camera results and simulated speech re-enter the event stream with their own source and ID.
- The [SQLite store](src/store.cpp) rebuilds each model context from its trigger and relevant stored evidence. A camera follow-up includes its task, current hypothesis and baseline. Decisions commit the cycle, input IDs, edits, outbox entries and event acknowledgement in one transaction. Each item revision retains its evidence links. Persistent databases use WAL and foreign keys.
- The [model and camera interfaces](include/miranda/robot.hpp) separate decisions from evidence acquisition. The [replay adapters](src/replay.cpp) implement both with ordinary fixture data. A model receives the current context. Only the replay driver and camera adapter have access to the sensor timeline.
- The [initial migration](migrations/001_initial.sql) is embedded at build time. One replay process owns the timeline. Read-only inspection also works from a separate process. Resuming the same fixture from the same database preserves the virtual clock and deduplicates inputs, timer activations and action results.

## Verification and scope

The replay, service and live adapter suites exercise restart recovery, fresh-frame selection, stale results, invalid model output, outages, microphone segmentation and camera disconnects. The adapter tests start an HTTP fixture on loopback and work without model weights or devices.

In an unscripted initiative trial the 27B model received a synthetic dial image with no transcript and no suggested question. It proposed testing whether the hand moved and chose a 60-second delay. It requested a fresh frame and correctly reported a small clockwise movement after comparing the two images. An earlier trial using only a written baseline missed the same movement. In the audio check, the detector accepted synthesized speech, rejected all 100 test windows of seeded noise, and the model answered “Say hello” with “Hello!”

The real-model probe synthesized “What color is the image?”, recovered the question with Whisper, passed two different RGB images into the C++ inference path, checked that the answers matched red and blue, and synthesized both replies. Both Qwen3.5-4B and Qwen3.8-27B passed. On this host, the 27B model ran with llama.cpp build 13137 (commit `9fb86cce2`) on an RTX 4090. In one run, llama.cpp reported 0.52 s and 0.39 s for the two image-question requests, excluding audio and viewer overhead.

With Caramel-2 and the 27B model loaded together, the probe recovered “What color is the image?” through Whisper and synthesized the red and blue replies.

In an earlier test with Piper, the live Hotfish viewer completed a 180-frame smoke run with the physical webcam, microphone and speaker enabled. Sampled peak memory for the llama-server GPU process was 17,274 MiB. A separate device test received three webcam frames and 1,760 microphone samples and completed one Piper utterance through the default audio output. The eight-hour endurance trial remains outstanding.
