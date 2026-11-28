"""Sum CUDA kernels launched by the marked PixelUMM operators."""
import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import re


def events(path):
    """Iterate the Chrome event array without loading the entire trace into memory."""
    decoder = json.JSONDecoder()
    with gzip.open(path, "rt") as stream:
        buffer = ""
        while True:
            chunk = stream.read(262144)
            if not chunk:
                raise ValueError("Trace has no traceEvents array")
            buffer += chunk
            match = re.search(r'"traceEvents"\s*:\s*\[', buffer)
            if match:
                position = match.end()
                break

        while True:
            while position < len(buffer) and buffer[position] in " \t\r\n,":
                position += 1
            if position < len(buffer) and buffer[position] == "]":
                return
            try:
                event, end = decoder.raw_decode(buffer, position)
            except json.JSONDecodeError:
                chunk = stream.read(262144)
                if not chunk:
                    raise
                buffer = buffer[position:] + chunk
                position = 0
                continue
            yield event
            position = end


def read_trace(path):
    names = ("PixelUMM native activation", "PixelUMM native GEMM")
    scopes = {name: defaultdict(list) for name in names}
    for event in events(path):
        if event.get("cat") == "user_annotation" and event.get("name") in scopes:
            start = event["ts"]
            scopes[event["name"]][event["pid"], event["tid"]].append((start, start + event["dur"]))

    starts = {}
    for name, threads in scopes.items():
        if not threads:
            raise ValueError(f"Trace has no {name!r} scope")
        for thread, spans in threads.items():
            spans.sort()
            starts[name, thread] = [start for start, _ in spans]

    associations = {}
    for event in events(path):
        if event.get("cat") not in ("cuda_runtime", "cuda_driver") or "Launch" not in event.get("name", ""):
            continue
        thread = event["pid"], event["tid"]
        for name, threads in scopes.items():
            if thread not in threads:
                continue
            index = bisect_right(starts[name, thread], event["ts"]) - 1
            correlation = event.get("args", {}).get("correlation")
            if correlation and index >= 0 and event["ts"] < threads[thread][index][1]:
                associations[correlation] = name

    durations = {name: Counter() for name in names}
    counts = {name: Counter() for name in names}
    for event in events(path):
        if event.get("cat") != "kernel":
            continue
        label = associations.get(event.get("args", {}).get("correlation"))
        if label:
            counts[label][event["name"]] += 1
            durations[label][event["name"]] += event["dur"] / 1000

    return {
        name: {
            "calls": sum(len(spans) for spans in scopes[name].values()),
            "kernels": sum(counts[name].values()),
            "device_ms": sum(durations[name].values()),
        }
        for name in names
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    print(json.dumps(read_trace(parser.parse_args().trace), indent=2))
