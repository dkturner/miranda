"""Install the pinned live profile into build/; run once before going offline."""
import argparse
from hashlib import file_digest
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.request import urlopen

BUILD = Path(__file__).resolve().parents[1]/"build"
MODELS = [
    ("unsloth/Qwen3.8-27B-GGUF", "4af51b3542f775b0a8e4b310bfb3f17e01c306c9", "qwen3.8-27b", {
        "Qwen3.8-27B-UD-Q4_K_M.gguf": "1bce504dfecd84153666928a41d8a66706f0158d3a317bc5196b72819d7dc529",
        "mmproj-F16.gguf": "cbb841a9ee0636b2ec172f5bb8df2ea8dfeb01e90fe7c6126581d662a0b4e43e",
    }),
    ("Systran/faster-whisper-tiny.en", "0d3d19a32d3338f10357c0889762bd8d64bbdeba", "whisper-tiny.en", {
        "config.json": "14b1b421a90349bc551b881461426b561a874049cb9e4c4864f2ca384f6a7cc5",
        "model.bin": "1a5afae06a4db91c975c9a9d78be5cc110ee4ea022ad57d55492e4550e936b2a",
        "tokenizer.json": "929c5252409436dce1b38a75d1abbcb5e132d170d8e324e4e04ed915fa2d22df",
        "vocabulary.txt": "ff77588746d3a2595d32ab5b69ffd7b95ce2441ac57533cb66fc3eb575a115cf",
    }),
    ("naklecha/caramel-2", "c9d3330b16626cbbf49339387c67386326aed792", "caramel-2", {
        "config.json": "8e1d5c0363d9cc824d7ac4030c7e67234c4a518566d9ad15b9275b634d2b937e",
        "tokenizer.json": "f8984687e4a92a3503d521396d454b7d68e9fdaab2a0288eb3536c7c1aa4bc20",
        "model.safetensors": "8b450164f911c252e4bf3c6814acc4baf7c1c77d9c991fa0c129da07a87ff08a",
        "vocoder.safetensors": "ca9f684d651c06ce388a091300afac81675102c10a11b39f4454adc721fe1e73",
        "voices.safetensors": "d7d9b56e15e1a2be6a4200cfae415a86f3c91ef6122a85a1a35ff747dd6f76f1",
        "LICENSE": "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30",
        "NOTICE": "fbcaaf333db910e44f017df16ef68cc35e75f0e822a4a09b4f06dd9e67404ce1",
    }),
    ("axiomofmind/Caramel-2-Pytorch", "8ec88a0d4594e679b172e497c1f9be6c3da1c9cd", "caramel-2", {
        "generate_caramel2.py": "9ce2dec0b8529d119fb0bf414ddcd2e22b714fff3e4948871a248c25f8b9566b",
    }),
]


def verify(path, digest):
    with path.open("rb") as source:
        if file_digest(source,"sha256").hexdigest() != digest:
            raise ValueError(f"Checksum mismatch: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=BUILD)
    dest = parser.parse_args().dest
    for repo, revision, directory, files in MODELS:
        root = dest/directory
        root.mkdir(parents=True,exist_ok=True)
        for name, digest in files.items():
            target = root/Path(name).name
            if target.exists():
                verify(target,digest)
            else:
                with TemporaryDirectory(dir=root) as scratch:
                    path = Path(scratch)/target.name
                    with urlopen(f"https://huggingface.co/{repo}/resolve/{revision}/{name}",timeout=90) as source, path.open("wb") as out:
                        copyfileobj(source,out)
                    verify(path,digest)
                    path.replace(target)
            print(f"Verified {target.name}",flush=True)


if __name__ == "__main__":
    main()
