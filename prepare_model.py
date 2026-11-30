"""Assemble the measured Qwen-Image-2512 checkpoint from two pinned public repositories."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import snapshot_download


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="Directory for the assembled pipeline")
    args = parser.parse_args()
    dest = args.destination.resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    layout = json.loads(Path(__file__).with_name("model-layout.json").read_bytes())
    expected = {entry["path"] for group in layout for entry in group["files"]}
    existing = {str(path.relative_to(dest)) for path in dest.rglob("*") if path.is_file()}
    if existing and existing != expected:
        parser.error("The destination contains a different pipeline")
    with TemporaryDirectory(dir=dest.parent) as folder:
        assembled = Path(folder) / "model"
        for group in layout:
            source = dest
            if not existing:
                source = Path(snapshot_download(
                    repo_id=group["repo"], revision=group["revision"],
                    allow_patterns=[entry["path"] for entry in group["files"]],
                ))
            for entry in group["files"]:
                path = source / entry["path"]
                if path.stat().st_size != entry["bytes"]:
                    raise ValueError(f"Size mismatch for {entry['path']}")
                with path.open("rb") as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                if digest != entry["sha256"]:
                    raise ValueError(f"SHA-256 mismatch for {entry['path']}")
                if not existing:
                    target = assembled / entry["path"]
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.symlink_to(path.resolve())
        if not existing:
            assembled.rename(dest)
    print(dest)


if __name__ == "__main__":
    main()
