"""Assemble the benchmark's native Hy-Nomas loader layout from two pinned snapshots."""

import argparse
import hashlib
import json
from pathlib import Path

REPOS = {
    "Hy-Nomas-Diffusers": ("tencent/Hy-Nomas-Diffusers", "a1ae04d11ae4ea176d1f76de634c115944f9882d"),
    "Qwen2.5-VL-7B-Instruct": ("Qwen/Qwen2.5-VL-7B-Instruct", "cc594898137f460bfe9f0759e9844b3ce807cfb5"),
}


def header(file):
    size = int.from_bytes(file.read(8), "little")
    assert 0 < size < 32 * 1024**2
    return file.read(size)


def native_name(name):
    return name.replace(".attn.", ".")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--snapshots", type=Path, help="Parent of both pinned local snapshot directories")
    parser.add_argument("--verify-layout", action="store_true", help="Check an existing matching model's headers and component configs")
    args = parser.parse_args()
    dest = args.destination.resolve()
    layout = json.loads(Path(__file__).with_name("model-layout.json").read_bytes())
    if args.snapshots:
        src = {alias: (args.snapshots / alias).resolve() for alias in REPOS}
    else:
        from huggingface_hub import snapshot_download
        src = {alias: Path(snapshot_download(repo, revision=rev)) for alias, (repo, rev) in REPOS.items()}
    if not args.verify_layout:
        dest.mkdir(parents=True, exist_ok=False)
    for name, config in layout["configs"].items():
        path = dest / name
        if args.verify_layout:
            assert json.loads(path.read_bytes()) == config
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(config, indent=2) + "\n")
    for name, (alias, original) in layout["links"].items():
        target = src[alias] / original
        assert target.is_file()
        if args.verify_layout:
            assert (dest / name).samefile(target)
        else:
            (dest / name).symlink_to(target)
    renamed = 0
    source = src["Hy-Nomas-Diffusers"] / "transformer"
    for shard, expected in layout["shards"].items():
        with (source / shard).open("rb") as reader:
            original = header(reader)
            assert hashlib.sha256(original).hexdigest() == expected["source_header_sha256"]
            tensors = json.loads(original)
            translated = {native_name(key): value for key, value in tensors.items()}
            assert len(translated) == len(tensors)
            renamed += sum(native_name(key) != key for key in tensors)
            path = dest / "transformer" / shard
            assert reader.tell() + expected["payload_bytes"] == (source / shard).stat().st_size
            if args.verify_layout:
                with path.open("rb") as existing:
                    assert json.loads(header(existing)) == translated
                    assert existing.tell() + expected["payload_bytes"] == path.stat().st_size
                continue
            data = json.dumps(translated, separators=(",", ":")).encode()
            data += b" " * (-len(data) % 8)
            digest = hashlib.sha256()
            with path.open("xb") as writer:
                writer.write(len(data).to_bytes(8, "little"))
                writer.write(data)
                while block := reader.read(8 * 1024**2):
                    writer.write(block)
                    digest.update(block)
            assert digest.hexdigest() == expected["payload_sha256"]
    assert renamed == layout["renamed_keys"]
    name = "diffusion_pytorch_model.safetensors.index.json"
    index = json.loads((source / name).read_bytes())
    index["weight_map"] = {native_name(key): value for key, value in index["weight_map"].items()}
    target = dest / "transformer" / name
    if args.verify_layout:
        assert json.loads(target.read_bytes()) == index
    else:
        target.write_text(json.dumps(index, indent=2) + "\n")
    print(dest)


if __name__ == "__main__":
    main()
