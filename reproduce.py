"""Time a local native image-edit POST, URL retrieval and complete file write."""
import argparse
import hashlib
import io
import json
import math
import statistics
import time
from pathlib import Path
from urllib.parse import urljoin, urlsplit

import requests
from PIL import Image

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:32114")
    parser.add_argument("--server-output", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--control", type=Path)
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    args.out.mkdir(parents=True, exist_ok=False)
    inputs = json.loads((here / "requests.json").read_bytes())
    rows = []
    with requests.Session() as client:
        client.trust_env = False
        client.get(args.url + "/health", timeout=5).raise_for_status()
        for i, prompt in enumerate([0, 1, 0] + [1, 0] * 4):
            perf = args.server_output.resolve() / f"{i}-perf.json"
            request = dict(inputs["primary_requests"][prompt], perf_dump_path=str(perf))
            start_ns = time.time_ns()
            start = time.perf_counter()
            (args.out / f"{i}-request.json").write_text(json.dumps(request, indent=2))
            reference = (here / "input.png").read_bytes()
            assert hashlib.sha256(reference).hexdigest() == inputs["reference_sha256"]
            reply = client.post(
                args.url + "/v1/images/edits", data=request,
                files={"image": ("reference.png", reference, "image/png")}, timeout=600,
            )
            reply.raise_for_status()
            item, = reply.json()["data"]
            path = item["url"]
            (args.out / f"{i}-delivery.json").write_text(json.dumps(
                dict(returned_url=path, urls=[path], fields=sorted(item)), indent=2,
            ))
            url = urljoin(args.url + "/", path)
            assert urlsplit(url)[:2] == urlsplit(args.url)[:2]
            image_reply = client.get(url, timeout=120, allow_redirects=False)
            assert image_reply.status_code == 200
            png = image_reply.content
            (args.out / f"{i}.png").write_bytes(png)
            end_ns = time.time_ns()
            latency_ms = (time.perf_counter() - start) * 1000
            with Image.open(io.BytesIO(png)) as image:
                image.load()
                assert image.format == "PNG" and image.size == (2048, 2048)
            if args.control:
                assert png == (args.control / f"{i}.png").read_bytes()
            report = json.loads(perf.read_bytes())
            rows.append(dict(i=i, prompt=prompt, start_ns=start_ns, end_ns=end_ns,
                             ms=latency_ms, sha256=hashlib.sha256(png).hexdigest(),
                             stages=report["steps"], memory=report["memory_checkpoints"]["runtime_peak"]))
    measured = rows[3:]
    times = sorted(v["ms"] for v in measured)
    summary = dict(mean_ms=statistics.mean(times), p50_ms=statistics.median(times),
                   p95_ms=times[math.ceil(.95 * len(times)) - 1],
                   requests_per_second=len(times) * 1e9 / (measured[-1]["end_ns"] - measured[0]["start_ns"]))
    (args.out / "results.json").write_text(json.dumps(dict(summary=summary, requests=rows), indent=2))
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
