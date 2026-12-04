"""Send alternating FLUX.2-klein-4B requests to one local SGLang server."""
import argparse
import base64
import hashlib
import json
import statistics
import time
import urllib.request
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--port", default=30000, type=int)
p.add_argument("--size", type=int, choices=(512, 1024), required=True)
p.add_argument("--requests", type=int, default=12)
p.add_argument("--out", type=Path, required=True)
args = p.parse_args()
args.out.mkdir(parents=True, exist_ok=False)
prompts = json.loads((Path(__file__).parent / "prompts.json").read_text())
latencies = []
with (args.out / "requests.jsonl").open("x") as logfile:
    for i in range(args.requests):
        name = ("image_short", "image_long")[i % 2]
        body = dict(prompt=prompts[name], seed=1234, generator_device="cpu", n=1,
                    size=f"{args.size}x{args.size}", guidance_scale=1.0, num_inference_steps=4,
                    response_format="b64_json", output_format="png", output_compression=0)
        request = urllib.request.Request(
            f"http://127.0.0.1:{args.port}/v1/images/generations",
            data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        start = time.monotonic_ns()
        with urllib.request.urlopen(request, timeout=300) as response:
            data = json.loads(response.read())
        image = base64.b64decode(data["data"][0]["b64_json"], validate=True)
        path = args.out / f"{i:03}-{name}.png"
        path.write_bytes(image)
        elapsed_ms = (time.monotonic_ns() - start) / 1e6
        latencies.append(elapsed_ms)
        print(json.dumps(dict(id=data["id"], prompt=name, ms=elapsed_ms,
                              file=path.name, sha256=hashlib.sha256(image).hexdigest())),
              file=logfile, flush=True)
print(json.dumps(dict(requests=len(latencies), median_ms=statistics.median(latencies))))
