"""Measure one fresh native Qwen-Image-2512 NVFP4 server with the two archived HTTP requests."""
import argparse
import base64
import hashlib
import io
import json
import math
from pathlib import Path
import statistics
import time

from PIL import Image
import requests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:32114")
    parser.add_argument("--out", type=Path, required=True, help="New client output directory on the server host")
    parser.add_argument("--server-output", type=Path, required=True, help="Absolute directory passed to sglang serve --output-path")
    parser.add_argument("--control", type=Path, help="Optional completed baseline run for exact PNG comparison")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    server_output = args.server_output.resolve()
    inputs = json.loads(Path(__file__).with_name("requests.json").read_bytes())
    rows = []
    with requests.Session() as client:
        client.trust_env = False
        client.get(args.url + "/health", timeout=5).raise_for_status()
        for i, prompt in enumerate([0, 1, 0] + [1, 0] * 4):
            perf = server_output / f"{i}-perf.json"
            request = dict(inputs[prompt], perf_dump_path=str(perf))
            start_ns = time.time_ns()
            start = time.perf_counter()
            (args.out / f"{i}-request.json").write_text(json.dumps(request, indent=2))
            reply = client.post(args.url + "/v1/images/generations", json=request, timeout=600)
            reply.raise_for_status()
            response, = reply.json()["data"]
            png = base64.b64decode(response["b64_json"], validate=True)
            (args.out / f"{i}.png").write_bytes(png)
            stop_ns = time.time_ns()
            ms = (time.perf_counter() - start) * 1000
            with Image.open(io.BytesIO(png)) as image:
                image.load()
                assert image.size == (1328, 1328) and image.format == "PNG"
            if args.control is not None:
                assert png == (args.control / f"{i}.png").read_bytes(), i
            report = json.loads(perf.read_bytes())
            rows.append(dict(index=i, prompt=prompt, e2e_ms=ms, start_ns=start_ns, end_ns=stop_ns,
                             sha256=hashlib.sha256(png).hexdigest(), stages=report["steps"],
                             memory=report["memory_checkpoints"]["runtime_peak"]))
    for prompt in (0, 1):
        assert len({r["sha256"] for r in rows if r["prompt"] == prompt}) == 1
    measured = rows[3:]
    elapsed = sorted(row["e2e_ms"] for row in measured)
    result = dict(mean_ms=statistics.mean(elapsed), p50_ms=statistics.median(elapsed),
                  p95_ms=elapsed[math.ceil(0.95 * len(elapsed)) - 1],
                  requests_per_second=len(measured) * 1e9 / (measured[-1]["end_ns"] - measured[0]["start_ns"]))
    (args.out / "results.json").write_text(json.dumps(dict(summary=result, requests=rows), indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
