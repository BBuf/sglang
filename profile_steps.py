"""Attribute HiDream's per-step SDPA calls and their GPU kernels in a Kineto trace."""

import argparse
import bisect
import gzip
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

DENSE = "aten::_scaled_dot_product_efficient_attention"
FLASH = "aten::_scaled_dot_product_flash_attention"
LEAVES = {
    "aten::_efficient_attention_forward": "dense",
    "aten::_flash_attention_forward": "flash",
}


def trace_events(path):
    opener = gzip.open if path.suffix == ".gz" else open
    decoder = json.JSONDecoder()
    with opener(path, "rt") as stream:
        buf = ""
        while not (match := re.search(r'"traceEvents"\s*:\s*\[', buf)):
            more = stream.read(65536)
            if not more or len(buf) > 16_000_000:
                raise ValueError("traceEvents array missing")
            buf += more
        pos = match.end()
        while True:
            while pos < len(buf) and buf[pos] in " \t\r\n,":
                pos += 1
            if pos < len(buf) and buf[pos] == "]":
                return
            try:
                obj, pos = decoder.raw_decode(buf, pos)
            except json.JSONDecodeError:
                more = stream.read(512 * 1024)
                if not more:
                    raise
                buf = buf[pos:] + more
                pos = 0
                continue
            yield obj


def classify(name, attrs):
    q, k, v = attrs["Input Dims"][:3]
    concrete = attrs["Concrete Inputs"]
    if len(q) != 4 or q[0] != 1 or q[1] != 32 or q[3] != 128 or k != v:
        return "other"
    if name == DENSE and k == q and concrete[6] == "False":
        return "dense"
    if name == FLASH and k[1] == 8 and q[2] == k[2] and concrete[4] == "True":
        return "prefix"
    if name == FLASH and k[1] == 8 and q[2] == 4097 < k[2] and concrete[4] == "False":
        return "suffix"
    return "other"


def analyze(path, mode, start, count):
    steps = defaultdict(list)
    primary = defaultdict(list)
    leaves = {}
    launches = defaultdict(set)
    kernels = []
    for e in trace_events(path):
        if e.get("ph") != "X":
            continue
        cat, name = e.get("cat"), e["name"]
        attrs = e.get("args", {})
        lane = (e["pid"], e["tid"])
        ts, end = e["ts"], e["ts"] + e.get("dur", 0)
        if cat == "user_annotation" and (
            m := re.fullmatch(r"ProfilerStep#(\d+)", name)
        ):
            steps[lane].append((ts, end, int(m[1])))
        elif cat == "cpu_op" and name in (DENSE, FLASH):
            q, k = attrs["Input Dims"][:2]
            primary[lane].append(
                (ts, end, classify(name, attrs), f"{q[1]}x{q[2]}/{k[1]}x{k[2]}")
            )
        elif cat == "cpu_op" and name in LEAVES:
            leaves[(e["pid"], attrs["External id"])] = (lane, ts, end, LEAVES[name])
        elif cat in ("cuda_runtime", "cuda_driver") and "Launch" in name:
            if (
                corr := attrs.get("correlation")
            ) is not None and "External id" in attrs:
                launches[corr].add((e["pid"], attrs["External id"]))
        elif cat == "kernel" and (
            "fmha_cutlass" in name.lower() or "flash_fwd_kernel" in name.lower()
        ):
            kernels.append((attrs.get("correlation"), name, e["dur"]))

    def by_lane(events):
        out = {}
        for lane, seq in events.items():
            seq.sort()
            out[lane] = ([r[0] for r in seq], seq)
        return out

    def encloses(index, lane, begin, end):
        if lane not in index:
            return None
        ts, seq = index[lane]
        pos = bisect.bisect_right(ts, begin) - 1
        if pos >= 0 and seq[pos][1] + 0.01 >= end:
            return seq[pos]
        return None

    step_idx = by_lane(steps)
    op_idx = by_lane(primary)
    records = {
        step: {
            "step": step,
            "calls": Counter(),
            "gpu": Counter(),
            "shapes": Counter(),
            "gpu_ms": 0.0,
        }
        for seq in steps.values()
        for _, _, step in seq
    }
    unattached = Counter()
    for lane, ops in primary.items():
        for ts, end, kind, shape in ops:
            scope = encloses(step_idx, lane, ts, end)
            if scope is None:
                unattached["cpu_outside_step"] += 1
                continue
            row = records[scope[2]]
            row["calls"][kind] += 1
            row["shapes"][kind + ":" + shape] += 1

    syms = Counter()
    for corr, name, duration in kernels:
        matching = [leaves[k] for k in launches.get(corr, ()) if k in leaves]
        if len(matching) != 1:
            unattached["kernel_without_unique_host_leaf"] += 1
            continue
        lane, ts, end, leaf_type = matching[0]
        op = encloses(op_idx, lane, ts, end)
        scope = encloses(step_idx, lane, ts, end)
        if op is None or scope is None:
            unattached["kernel_without_enclosing_step_or_op"] += 1
            continue
        kind = op[2]
        if not (
            (
                kind == "dense"
                and leaf_type == "dense"
                and "fmha_cutlass" in name.lower()
            )
            or (
                kind in ("prefix", "suffix")
                and leaf_type == "flash"
                and "flash_fwd_kernel" in name.lower()
            )
        ):
            unattached["kernel_op_disagreement"] += 1
            continue
        row = records[scope[2]]
        row["gpu"][kind] += 1
        row["gpu_ms"] += duration / 1000
        syms[name] += 1
    expected = list(range(start, start + count))
    errors = []
    if sorted(records) != expected:
        errors.append(
            f"CPU profiler step indices {sorted(records)} differ from {expected}"
        )
    for i, row in sorted(records.items()):
        dense = mode == "dense" or (mode == "late" and i < 38)
        wanted = {"dense": 72} if dense else {"prefix": 72, "suffix": 72}
        if dict(row["calls"]) != wanted:
            errors.append(
                f"step {i} CPU SDPA counts {row['calls']} differ from {wanted}"
            )
        if dict(row["gpu"]) != wanted:
            errors.append(
                f"step {i} correlated GPU counts {row['gpu']} differ from {wanted}"
            )
        shapes = (
            {"dense:32x4121/32x4121": 36, "dense:32x4107/32x4107": 36}
            if dense
            else {
                "prefix:32x24/8x24": 36,
                "prefix:32x10/8x10": 36,
                "suffix:32x4097/8x4121": 36,
                "suffix:32x4097/8x4107": 36,
            }
        )
        if dict(row["shapes"]) != shapes:
            errors.append(
                f"step {i} conditional or unconditional input shapes differ from the short-prompt request"
            )
        row["gpu_ms"] = round(row["gpu_ms"], 5)
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    return {
        "mode": mode,
        "trace_sha256": digest,
        "steps": [records[i] for i in sorted(records)],
        "validated": not errors,
        "errors": errors,
        "unassigned": unattached,
        "kernel_symbols": syms,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--mode", required=True, choices=["dense", "grouped", "late"])
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--steps", type=int, default=50)
    args = parser.parse_args()
    report = analyze(args.trace, args.mode, args.start, args.steps)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                "steps": len(report["steps"]),
                "errors": report["errors"],
                "unassigned": report["unassigned"],
            }
        )
    )
    raise SystemExit(0 if report["validated"] else 1)
