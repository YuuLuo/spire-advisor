"""Download explicitly selected v2.1 official release assets with fixed SHA-256."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import urllib.request

BASE = "https://github.com/YuuLuo/spirenet/releases/download/v2.1/"
ASSETS = {
    "IRONCLAD": ("IRONCLAD-S49-v41954-ema.pt", "7834cb9f99c75aaee9eb7b919f4fcf1b2ed443b529907e9d014df23ee33fc686", 77827303),
    "SILENT": ("SILENT-S35v3-v133333-ema.pt", "b3b7951fce2e4c98fad5dbe3165e62cd116ed1bb883838f62853fc3ed594c3dc", 73861373),
    "DEFECT": ("DEFECT-S48-v31332-ema.pt", "2d01ed05a3e529097b34e0dc906e9ce9b97beb3f5f1f783fbfcf468b24be774f", 76161175),
    "REGENT": ("REGENT-S58-v8515-ema.pt", "9df4b0e869a022458eb61ce163fbf0227a0f36a7cff7135e5fb6c4188a4841f2", 77844214),
    "NECROBINDER": ("NECROBINDER-S50-v43692-ema.pt", "6bc382f55902d4c4441d21909ce89d819ee787d1d82b4f337d38f704f41ab0f1", 77819738),
    "FOOL": ("FOOL-S44f-v186154-ema.pt", "c699cea2f6c8295ec1e2ce4eda685dfe451401ed8de6cf99e8e34c941f04a380", 77977299),
}


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def fetch(directory, character):
    name, expected, size = ASSETS[character]
    path = directory / name
    if path.is_symlink():
        raise ValueError("refusing symlink destination")
    if path.exists() and path.stat().st_size == size and digest(path) == expected:
        return name, {"sha256": expected, "character": character, "is_dread": False}
    if shutil.disk_usage(directory).free < size + 256 * 1024 * 1024:
        raise OSError("insufficient free disk space")
    temporary = None
    try:
        with urllib.request.urlopen(BASE + name, timeout=30) as response:
            with tempfile.NamedTemporaryFile(dir=directory, delete=False) as out:
                temporary = Path(out.name)
                remaining = size
                while remaining:
                    data = response.read(min(1024 * 1024, remaining))
                    if not data:
                        raise OSError("truncated download")
                    out.write(data)
                    remaining -= len(data)
                if response.read(1):
                    raise OSError("unexpected asset length")
        if digest(temporary) != expected:
            raise ValueError("official SHA-256 verification failed")
        temporary.replace(path)
        return name, {"sha256": expected, "character": character, "is_dread": False}
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("characters", nargs="+", choices=sorted(ASSETS))
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    rows = dict(fetch(args.directory, c) for c in dict.fromkeys(args.characters))
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=args.manifest.parent, delete=False) as out:
        json.dump(rows, out, indent=2)
        temp = Path(out.name)
    temp.replace(args.manifest)


if __name__ == "__main__":
    main()
