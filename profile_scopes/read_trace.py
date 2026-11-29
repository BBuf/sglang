"""Summarize camera projection and collective CUDA activity in a serving trace."""
import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path


def union_ms(intervals):
    duration = 0.0
    end = 0.0
    for left, right in sorted(intervals):
        duration += max(0.0, right - max(end, left))
        end = max(end, right)
    return duration / 1000


def profile(path):
    with gzip.open(path, "rt") as stream:
        trace = json.load(stream)
    events = trace["traceEvents"]
    scopes = [e for e in events if e.get("cat") == "user_annotation" and e.get("dur")]
    stage, = [e for e in scopes if e["name"] == "STAGE denoising_stage"]
    start = stage["ts"]
    finish = start + stage["dur"]
    ranges = defaultdict(list)
    for event in scopes:
        if event["name"] == "Nomas camera output projection" and start <= event["ts"] < finish:
            ranges[event["tid"]].append((event["ts"], event["ts"] + event["dur"]))
    starts = {}
    for thread, spans in ranges.items():
        spans.sort()
        assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:]))
        starts[thread] = [left for left, _ in spans]

    correlations = set()
    for event in events:
        if event.get("cat") not in ("cuda_driver", "cuda_runtime") or "launch" not in event["name"].lower():
            continue
        thread = event["tid"]
        if thread in ranges:
            index = bisect_right(starts[thread], event["ts"]) - 1
            if index >= 0 and event["ts"] < ranges[thread][index][1]:
                identifier = event.get("args", {}).get("correlation")
                if identifier is not None:
                    correlations.add(identifier)

    kernels = sorted((e for e in events if e.get("cat") == "kernel" and e.get("dur")), key=lambda e: e["ts"])
    matched = [e for e in kernels if e.get("args", {}).get("correlation") in correlations]
    collectives, compute, order = [], [], []
    operators = {e["args"]["External id"]: e for e in events
                 if e.get("cat") == "cpu_op" and "External id" in e.get("args", {})}
    operator_us = Counter()
    operator_count = Counter()
    residual_us = Counter()
    residual_count = Counter()
    stage_kernel_us = Counter()
    stage_kernel_count = Counter()
    for event in kernels:
        left = max(start, event["ts"])
        right = min(finish, event["ts"] + event["dur"])
        if left < right:
            stage_kernel_us[event["name"]] += right - left
            stage_kernel_count[event["name"]] += 1
            op = operators.get(event.get("args", {}).get("External id"))
            op_name = op["name"] if op else "(no CPU operator id)"
            operator_us[op_name] += right - left
            operator_count[op_name] += 1
            if op_name in ("aten::mul", "aten::add"):
                shape_key = (op_name, json.dumps(op["args"].get("Input Dims", [])))
                residual_us[shape_key] += right - left
                residual_count[shape_key] += 1
            if "nccl" in event["name"].lower():
                collectives.append((left, right))
                order.append(event["name"])
            else:
                compute.append((left, right))
    count = sum(map(len, ranges.values()))
    assert count > 0 and len(matched) >= count
    with path.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    return dict(
        rank=trace.get("distributedInfo", {}).get("rank", 0),
        trace_sha256=checksum,
        projection_forwards=count,
        projection_kernels=dict(Counter(e["name"] for e in matched)),
        projection_gpu_ms=sum(e["dur"] for e in matched) / 1000,
        denoise_stage_ms=stage["dur"] / 1000,
        collective_kernels=len(collectives),
        collective_order_sha256=hashlib.sha256(json.dumps(order).encode()).hexdigest(),
        active_collective_ms=union_ms(collectives),
        exposed_collective_ms=union_ms(collectives + compute) - union_ms(compute),
        stage_gpu_active_ms=union_ms(collectives + compute),
        top_stage_device_operators=[dict(operator=k, calls=operator_count[k], gpu_ms=duration/1000)
                                    for k, duration in operator_us.most_common(30)],
        residual_operator_shapes=[dict(operator=k[0], inputs=json.loads(k[1]), calls=residual_count[k], gpu_ms=duration/1000)
                                  for k, duration in residual_us.most_common(35)],
        top_stage_kernels=[dict(symbol=k, calls=stage_kernel_count[k], gpu_ms=duration/1000)
                           for k, duration in stage_kernel_us.most_common(24)],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("trace", type=Path)
    print(json.dumps(profile(parser.parse_args().trace), indent=2))
