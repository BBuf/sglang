"""Link dense SDPA and tensor-materializing ops to real CUDA launches and strides."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path


def analyze(path):
    with gzip.open(path, "rt") as f:
        events = json.load(f)["traceEvents"]
    scopes = {}
    runtime = {}
    kernels = []
    for e in events:
        if e.get("ph") != "X":
            continue
        a = e.get("args", {})
        cat = e.get("cat")
        if cat == "cpu_op" and "External id" in a:
            scopes[a["External id"]] = (
                e["name"],
                a.get("Input Dims", []),
                a.get("Input Strides", []),
                a.get("Input type", []),
            )
        if (
            cat in {"cuda_runtime", "cuda_driver"}
            and "launch" in e["name"].lower()
            and "correlation" in a
        ):
            runtime[a["correlation"]] = a.get("External id")
        if cat == "kernel":
            kernels.append(e)
    counts = Counter()
    by_seq = Counter()
    time_us = Counter()
    symbols = defaultdict(set)
    samples = {}
    projections = {}
    for e in kernels:
        a = e.get("args", {})
        ext = runtime.get(a.get("correlation"))
        if ext is None:
            continue
        found = scopes.get(ext)
        if not found:
            continue
        op, ds, ss, dtypes = found
        if not ds:
            continue
        s = None
        if (
            op == "aten::mm"
            and len(ds) == 2
            and len(ds[0]) == 2
            and ds[0][0] in {4107, 4121}
        ):
            input_width = ds[0][1]
            output_width = ds[1][1]
            if (input_width, output_width) not in {
                (4096, 6144),
                (4096, 4096),
                (4096, 24576),
                (12288, 4096),
            }:
                continue
            assert a.get("External id") == ext
            key = f"{ds[0][0]}x{input_width}x{output_width}"
            row = projections.setdefault(
                key, dict(input_types=dtypes, kernels=Counter())
            )
            row["kernels"][e["name"]] += 1
            continue
        if op == "aten::_efficient_attention_forward":
            if ds[0][1] not in {4107, 4121}:
                continue
            s = ds[0][1]
            qdim = ds[0]
            if qdim == [1, s, 32, 128] and ds[1] == qdim and ds[2] == qdim:
                kind = "main dense"
            elif (
                qdim == [1, s, 32, 128]
                and ds[1] == ds[2] == [1, s, 8, 128]
                and ss[1][1:3] == [1024, 128]
                and ss[2][1:3] == [6144, 128]
            ):
                kind = "native dense"
            else:
                kind = "unmatched dense"
        elif op == "aten::copy_":
            if len(ds) < 2 or len(ss) < 2:
                continue
            shape = ds[1]
            if (
                len(shape) == 5
                and shape[:3] == [1, 8, 4]
                and shape[3] in {4107, 4121}
                and shape[4] == 128
            ):
                s = shape[3]
                kind = {1024: "expanded K", 6144: "expanded V"}.get(
                    ss[1][3], "unmatched expanded"
                )
            elif (
                len(shape) == 4
                and shape[1:] == [8, 4, 128]
                and shape[0] in {4107, 4121}
            ):
                s = shape[0]
                kind = "output flatten"
            elif (
                len(shape) == 4
                and shape[:2] == [1, 1]
                and shape[2] == shape[3]
                and shape[2] in {4107, 4121}
            ):
                s = shape[2]
                kind = "mask pad"
            else:
                continue
        else:
            continue
        assert a.get("External id") == ext, (e["name"], a.get("External id"), ext)
        counts[kind] += 1
        by_seq[f"{kind}/{s}"] += 1
        time_us[kind] += e["dur"]
        symbols[kind].add(e["name"])
        samples.setdefault(
            f"{kind}/{s}",
            dict(
                external=ext,
                correlation=a["correlation"],
                input_shapes=ds[:4],
                input_strides=ss[:4],
            ),
        )
    return dict(
        projection_gemms=projections,
        counts=counts,
        summed_gpu_ms={k: v / 1000 for k, v in time_us.items()},
        by_shape=by_seq,
        symbols={k: sorted(v) for k, v in symbols.items()},
        samples=samples,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace", type=Path)
    args = p.parse_args()
    print(json.dumps(analyze(args.trace), indent=2))
