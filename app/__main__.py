import argparse
from contextlib import ExitStack
import os
from pathlib import Path
import signal
import sys
import time

from . import BUILD


def run_headless(service, audio, camera, simulated):
    from .camera import Capture
    with ExitStack() as devices:
        if camera or simulated:
            devices.enter_context(Capture(service, camera))
        devices.enter_context(audio)
        event_id = frame_id = 0
        try:
            while True:
                packet = service.poll(event_id, frame_id)
                if packet["error"]:
                    raise RuntimeError(packet["error"])
                if packet["frame"]:
                    frame_id = packet["frame"][0]
                for event_id, _, kind, text in packet["events"]:
                    print(f"[{kind}] {text}", flush=True)
                for caption, at, text in packet["playback"]:
                    audio.say(caption, text, at)
                time.sleep(0.2)
        except KeyboardInterrupt:
            pass


def main():
    parser = argparse.ArgumentParser(description="Show Miranda and her current visual investigation.")
    parser.add_argument("--live", action="store_true", help="Enable webcam, microphone, voice and local inference")
    parser.add_argument("--headless", action="store_true", help="Run the model and notebook without a window. Devices are optional")
    parser.add_argument("--internet", action=argparse.BooleanOptionalAction, default=None,
                        help="Search the public web and read pages (default on when running with a local model)")
    parser.add_argument("--sleep-batch", type=int, choices=range(2, 13), default=6, metavar="2-12",
                        help="Consolidate this many new experiences per sleep phase (default 6)")
    parser.add_argument("--python-sandbox", action=argparse.BooleanOptionalAction, default=None,
                        help="Offer isolated Python during reflection (default on with local inference)")
    parser.add_argument("--wheelhouse", type=Path, default=BUILD/"sandbox-wheels",
                        help="Directory of Python wheels Miranda may install inside a run")
    parser.add_argument("--probe", action="store_true", help="Test real local models with two images and synthesized speech")
    parser.add_argument("--camera", nargs="?", const="/dev/video0", metavar="DEVICE",
                        help="Linux webcam (default for --live: /dev/video0). Use 'simulated' for calibration")
    parser.add_argument("--mic", action="store_true", help="Enable microphone transcription and model replies")
    parser.add_argument("--mic-source", metavar="NAME", help="Enable a specific PulseAudio or PipeWire microphone source")
    parser.add_argument("--speaker", action="store_true", help="Play captions using the local Caramel-2 voice")
    parser.add_argument("--whisper", type=Path, default=BUILD/"whisper-tiny.en", help="Local faster-whisper model directory")
    parser.add_argument("--voice", default="caramel-2-female",
                        help="Caramel-2 preset (caramel-2-female or caramel-2-male), or a Piper .onnx path")
    parser.add_argument("--model", type=Path, help="Local vision-capable GGUF to launch")
    parser.add_argument("--mmproj", type=Path, help="Matching vision projector")
    parser.add_argument("--llama-server", default=os.environ.get("LLAMA_SERVER"),
                        help="External llama.cpp server executable (default: selected by CMake)")
    parser.add_argument("--model-port", type=int, help="Use an existing llama.cpp server on 127.0.0.1")
    parser.add_argument("--alias", default="robot", help="Local model alias")
    parser.add_argument("--db", type=Path, help="SQLite service memory (default: per-camera user state directory)")
    data_home = Path(os.environ.get("XDG_DATA_HOME") or Path.home()/".local/share")
    parser.add_argument("--files-dir", type=Path, default=data_home/"miranda"/"files",
                        help="Folder shared with Miranda and opened by the Files button")
    parser.add_argument("--frames", type=int, help="Render a fixed number of frames for a smoke test")
    args = parser.parse_args()
    if args.frames is not None and args.frames < 1:
        parser.error("--frames must be positive")
    if args.model_port is not None and (not 1 <= args.model_port <= 65535 or args.model or args.mmproj):
        parser.error("--model-port takes a port between 1 and 65535 and uses an already-loaded model")
    if bool(args.model) != bool(args.mmproj):
        parser.error("--model and --mmproj must be supplied together")
    use_model = bool(args.live or args.headless or args.model or args.model_port or args.mic or args.mic_source or args.python_sandbox)
    internet = use_model if args.internet is None else args.internet
    if args.headless and args.frames:
        parser.error("--frames applies to the desktop viewer")
    camera = args.camera or ("/dev/video0" if args.live else None)
    camera = None if camera == "simulated" else camera
    source = str(Path(camera).resolve()) if camera else ("headless" if args.headless and args.camera is None else "calibration")
    sys.path.extend([str(BUILD),str(BUILD/"audio-packages")])
    try:
        from _miranda import ThinkingService, __file__ as module_file
        from .audio import Audio, Voice, Recognizer
        from .runtime import configured_server, model_server
        with ExitStack() as stack:
            if args.headless:
                def terminate(signum, frame):
                    raise SystemExit(0)
                old_handler = signal.signal(signal.SIGTERM, terminate)
                stack.callback(signal.signal, signal.SIGTERM, old_handler)
            voice = None
            gpu_voice = False
            if args.speaker or args.live or args.probe:
                if args.voice.endswith(".onnx"):
                    voice = Voice(Path(args.voice))
                else:
                    from .caramel import CaramelVoice
                    # Let llama.cpp fit its layers to the VRAM available after loading the voice.
                    voice = CaramelVoice(args.voice)
                    gpu_voice = voice.device.type == "cuda"
            port = args.model_port or 0
            if not port and (use_model or internet or args.probe):
                directory = BUILD/"qwen3.8-27b"
                binary = args.llama_server or configured_server(Path(module_file))
                port = stack.enter_context(model_server(binary, args.model or directory/"Qwen3.8-27B-UD-Q4_K_M.gguf",
                                                        args.mmproj or directory/"mmproj-F16.gguf", args.alias, gpu_voice=gpu_voice))
            recognizer = Recognizer(args.whisper) if args.mic or args.mic_source or args.live or args.probe else None
            if args.probe:
                from .probe import run
                run(ThinkingService,port,args.alias,recognizer,voice)
                return
            if args.db is None:
                from hashlib import blake2s
                state = Path(os.environ.get("XDG_STATE_HOME", Path.home()/".local/state")) / "miranda"
                key = blake2s(os.fsencode(source),digest_size=6).hexdigest() if camera else source
                args.db = state/f"{key}.sqlite"
            args.db.parent.mkdir(parents=True, exist_ok=True)
            from .shared_files import SharedFiles
            files = SharedFiles(args.files_dir)
            sandbox = None
            if port and args.python_sandbox is not False:
                from .sandbox import PythonSandbox
                try:
                    sandbox = PythonSandbox(args.wheelhouse, files.path)
                    sandbox.probe()
                except (OSError, RuntimeError) as error:
                    if args.python_sandbox:
                        raise RuntimeError(f"Python sandbox unavailable: {error}") from error
                    print(f"Python sandbox unavailable: {error}", file=sys.stderr)
                    sandbox = None
            service = ThinkingService(str(args.db), source, port, args.alias, internet, args.sleep_batch,
                                      sandbox.run if sandbox else None, sandbox.packages if sandbox else [],
                                      avatar=not args.headless, file_reader=files.inspect)
            stack.callback(service.stop)
            audio = Audio(service, recognizer, voice, lip_sync=not args.headless, mic_source=args.mic_source)
            if args.headless:
                run_headless(service, audio, camera, args.camera == "simulated")
            else:
                from .viewer import run
                run(service, camera, args.frames, audio, files.path)
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"miranda: {error}\n")


if __name__ == "__main__":
    main()
