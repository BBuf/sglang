"""Measure single-request SGLang image latency through the final HTTP response byte."""

import argparse
import base64
import hashlib
import http.client
import json
import struct
from math import ceil
from pathlib import Path
from statistics import median
from time import perf_counter_ns


def generate(payload, port):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=1800)
    try:
        start = perf_counter_ns()
        connection.request(
            "POST",
            "/v1/images/generations",
            body=payload,
            headers={"Content-Type": "application/json"},
        )
        response = connection.getresponse()
        data = response.read()
        end = perf_counter_ns()
        if response.status != 200:
            raise RuntimeError(
                f"HTTP {response.status}: {data[:4096].decode(errors='replace')}"
            )
        return start, end, data
    finally:
        connection.close()


def check_png(response, size):
    images = json.loads(response)["data"]
    if len(images) != 1:
        raise ValueError(f"expected one result, received {len(images)}")
    png = base64.b64decode(images[0]["b64_json"], validate=True)
    if png[:8] != b"\x89PNG\r\n\x1a\n" or png[12:16] != b"IHDR":
        raise ValueError("response did not contain a PNG image")
    if struct.unpack(">II", png[16:24]) != size:
        raise ValueError("response dimensions differ from workload")
    return hashlib.sha256(png).hexdigest()


def request_fields(case, prompt):
    return {
        **case["params"],
        **case["sglang"],
        "prompt": case["prompts"][prompt],
        "model": case["model_id"],
        "response_format": "b64_json",
        "output_format": "png",
    }


def warm(case, port):
    size = tuple(map(int, case["params"]["size"].split("x")))
    for key in ("short", "long"):
        _, _, response = generate(json.dumps(request_fields(case, key)).encode(), port)
        check_png(response, size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--workload", type=Path, default=Path(__file__).with_name("workload.json")
    )
    parser.add_argument("--port", type=int, default=14031)
    parser.add_argument(
        "--cycles", type=int, default=2, help="number of timed short/long pairs"
    )
    parser.add_argument(
        "--profile",
        action="store_true",
        help="send a single full-denoise profile request",
    )
    args = parser.parse_args()
    if args.cycles < 1:
        parser.error("--cycles must be positive")
    workload = json.loads(args.workload.read_text())
    size = tuple(int(s) for s in workload["params"]["size"].split("x"))
    payloads = {
        key: json.dumps(request_fields(workload, key)).encode()
        for key in ("short", "long")
    }
    warm(workload, args.port)

    if args.profile:
        request = json.loads(payloads["short"])
        request.update(profile=True, num_profiled_timesteps=-1)
        _, _, reply = generate(json.dumps(request).encode(), args.port)
        check_png(reply, size)
        print(json.loads(reply)["id"])
        return

    results = []
    for name in ("short", "long") * args.cycles:
        start, end, response = generate(payloads[name], args.port)
        results.append((name, start, end, response))

    # Decode and hash after every timed request has returned.
    rows = []
    for name, start, end, response in results:
        rows.append(
            {
                "prompt": name,
                "latency_s": (end - start) / 1e9,
                "png_sha256": check_png(response, size),
            }
        )
    latencies = sorted(row["latency_s"] for row in rows)
    span_s = (results[-1][2] - results[0][1]) / 1e9
    summary = {
        "requests": rows,
        "pooled_median_s": median(latencies),
        "p50_s": latencies[ceil(0.50 * len(rows)) - 1],
        "p95_s": latencies[ceil(0.95 * len(rows)) - 1],
        "images_per_s": len(rows) / span_s,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
