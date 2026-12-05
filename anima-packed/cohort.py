"""Measure an ordered native SGLang image workload against a local serving process."""
import argparse
import base64
import hashlib
import json
import math
from pathlib import Path
from statistics import median
import time
import uuid

import requests
from PIL import Image


def percentile(data, fraction):
    values = sorted(data)
    position = fraction * (len(values) - 1)
    lo, hi = math.floor(position), math.ceil(position)
    return values[lo] + (values[hi] - values[lo]) * (position - lo)


def run(endpoint, workload, output, reference, server_output):
    output.mkdir(parents=True, exist_ok=False)
    perf_dir = server_output.resolve() / "image-benchmark-perf" / uuid.uuid4().hex
    perf_dir.mkdir(parents=True)
    results = []
    with requests.Session() as http:
        response = http.get(endpoint + "/v1/models", timeout=10)
        response.raise_for_status()
        info, = response.json()["data"]
        if info["id"] != workload["model"] or info["pipeline_class"] != workload["pipeline"]:
            raise ValueError("Unexpected server model or native pipeline")
        for i, request in enumerate(workload["requests"]):
            name = f"{i:02}-{request['prompt_id']}"
            payload = dict(model=workload["model"], prompt=request["prompt"], negative_prompt="",
                seed=request["seed"], generator_device="cpu", size=f"{workload['width']}x{workload['height']}",
                n=1, num_inference_steps=workload["steps"], guidance_scale=workload["guidance"],
                quality=request["quality"], output_format="png", output_compression=0,
                response_format="b64_json", perf_dump_path=str(perf_dir / f"{name}.json"))
            (output / f"{name}-request.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2))
            started = time.perf_counter()
            if workload["task"] == "edit":
                if reference is None or hashlib.sha256(reference.read_bytes()).hexdigest() != workload["reference_sha256"]:
                    raise ValueError("Reference PNG does not match the workload")
                with reference.open("rb") as image:
                    response = http.post(endpoint + "/v1/images/edits", data=payload,
                                         files={"image": ("reference.png", image, "image/png")}, timeout=280)
            else:
                response = http.post(endpoint + "/v1/images/generations", json=payload, timeout=280)
            received = time.perf_counter()
            if not response.ok:
                (output / f"{name}-error.txt").write_text(response.text)
            response.raise_for_status()
            body = response.json()
            png = base64.b64decode(body["data"][0]["b64_json"], validate=True)
            file = output / f"{name}.png"
            file.write_bytes(png)
            saved = time.perf_counter()
            metadata = {**body, "data": [{k: v for k, v in item.items() if k != "b64_json"} for item in body["data"]]}
            (output / f"{name}-response.json").write_text(json.dumps(metadata))
            perf_bytes = Path(payload["perf_dump_path"]).read_bytes()
            (output / f"{name}-perf.json").write_bytes(perf_bytes)
            perf = json.loads(perf_bytes)
            assert perf["request_id"] == body["id"]
            with Image.open(file) as image:
                assert image.mode == workload["output_mode"] and image.size == (workload["width"], workload["height"])
            results.append(dict(name=name, sha256=hashlib.sha256(png).hexdigest(),
                                commit=perf["commit_hash"], request_id=body["id"],
                                started_monotonic_s=started, received_monotonic_s=received, saved_monotonic_s=saved,
                                http_ms=(received-started)*1000, saved_ms=(saved-started)*1000))
    timed = results[workload["warmup_requests"]:]
    summary = {k: {"p50": median(x[k] for x in timed), "p95": percentile([x[k] for x in timed], .95)}
               for k in ("http_ms", "saved_ms")}
    result = dict(model=info, warmup_requests=workload["warmup_requests"], requests=results, metrics_ms=summary,
                  client_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (output / "result.json").write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default="http://127.0.0.1:32150")
    parser.add_argument("--workload", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--server-output", type=Path, default=Path("outputs"), help="Server output directory shared by the local server and client")
    args = parser.parse_args()
    result = run(args.endpoint.rstrip("/"), json.loads(args.workload.read_text()), args.output, args.reference, args.server_output)
    print(json.dumps(result["metrics_ms"], indent=2))
