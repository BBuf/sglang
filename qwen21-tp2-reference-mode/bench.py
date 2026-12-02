"""Compare native Qwen-Image-2.1 Turbo reference-image edits on one GPU or two tensor-parallel ranks."""

import argparse
import base64
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import time

import requests


def percentile(samples, q):
    samples = sorted(samples)
    index = (len(samples) - 1) * q
    return samples[int(index)] * (1 - index % 1) + samples[math.ceil(index)] * (
        index % 1
    )


def measure(checkout, visit, args, workload):
    visit.mkdir(parents=True)
    env = dict(
        os.environ,
        PYTHONPATH=str(checkout.resolve() / "python"),
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        CUDA_VISIBLE_DEVICES=args.devices,
        OMP_NUM_THREADS="8",
    )
    cmd = [
        "taskset",
        "-c",
        args.cpu_set,
        "sglang",
        "serve",
        "--model-path",
        str(args.model.resolve()),
        "--model-id",
        workload["model"],
        "--pipeline-class-name",
        "QwenImage21Pipeline",
        "--backend",
        "sglang",
        "--num-gpus",
        str(len(args.devices.split(","))),
        "--tp-size",
        str(len(args.devices.split(","))),
        "--ulysses-degree",
        "1",
        "--component-residency",
        "all=resident",
        "--warmup-mode",
        "off",
        "--output-path",
        str(visit.resolve()),
        "--enable-breakable-cuda-graph",
        "false",
        "--enable-torch-compile",
        "false",
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--scheduler-port",
        str(args.port + 200),
        "--master-port",
        str(args.port + 400),
    ]
    source = subprocess.check_output(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True
    ).strip()
    subprocess.run(
        ["git", "-C", str(checkout), "diff", "--quiet", "HEAD", "--"], check=True
    )
    probe = (
        "import json,torch; "
        "print(json.dumps([str(torch.cuda.get_device_properties(i).uuid) "
        "for i in range(torch.cuda.device_count())]))"
    )
    gpu_uuids = json.loads(
        subprocess.check_output([sys.executable, "-c", probe], env=env, text=True)
    )
    requested = len(args.devices.split(","))
    if len(gpu_uuids) != requested or len(set(gpu_uuids)) != requested:
        raise ValueError(f"Expected {requested} distinct physical GPUs, got {gpu_uuids}")
    (visit / "launch.json").write_text(
        json.dumps({"source": source, "gpu_uuids": gpu_uuids, "command": cmd}, indent=2)
    )
    session = requests.Session()
    url = f"http://127.0.0.1:{args.port}"
    started = time.monotonic()
    with (visit / "server.log").open("w") as log:
        proc = subprocess.Popen(
            cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            while time.monotonic() - started < 600:
                if proc.poll() is not None:
                    raise RuntimeError(f"Server exited in {visit}")
                try:
                    response = session.get(url + "/v1/models", timeout=3)
                    if response.ok and response.json().get("data"):
                        info = response.json()["data"][0]
                        if not (
                            info["id"] == workload["model"]
                            and info["pipeline_class"] == "QwenImage21Pipeline"
                            and info["num_gpus"] == requested
                        ):
                            raise RuntimeError(
                                f"Unexpected serving configuration: {info}"
                            )
                        break
                except requests.RequestException:
                    pass
                time.sleep(1)
            else:
                raise TimeoutError("Server readiness")
            ready = time.monotonic() - started
            samples = []
            for i, row in enumerate(workload["requests"]):
                label = f"{i:02}-{row['prompt_id']}"
                payload = dict(
                    model=workload["model"],
                    prompt=row["prompt"],
                    seed=row["seed"],
                    n=1,
                    negative_prompt=workload["negative_prompt"],
                    generator_device=workload["seed_device"],
                    size=f"{workload['width']}x{workload['height']}",
                    num_inference_steps=workload["steps"],
                    guidance_scale=workload["guidance"],
                    output_format="png",
                    output_compression=0,
                    quality="lossless",
                    response_format="b64_json",
                    perf_dump_path=str((visit / (label + "-perf.json")).resolve()),
                )
                t0 = time.perf_counter()
                if (
                    hashlib.sha256(args.reference.read_bytes()).hexdigest()
                    != workload["reference_sha256"]
                ):
                    raise ValueError("Reference does not match workload.json")
                with args.reference.open("rb") as reference:
                    r = session.post(
                        url + "/v1/images/edits",
                        data=payload,
                        files={"image": ("reference.png", reference, "image/png")},
                        timeout=300,
                    )
                t1 = time.perf_counter()
                r.raise_for_status()
                png = base64.b64decode(r.json()["data"][0]["b64_json"], validate=True)
                (visit / (label + ".png")).write_bytes(png)
                t2 = time.perf_counter()
                samples.append(
                    dict(
                        label=label,
                        http_ms=(t1 - t0) * 1000,
                        saved_ms=(t2 - t0) * 1000,
                        sha256=hashlib.sha256(png).hexdigest(),
                    )
                )
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
            session.close()
    warm = samples[workload["warmup_requests"] :]
    result = dict(
        gpu_uuids=gpu_uuids,
        source=source,
        ready_s=ready,
        samples=samples,
        http_p50_ms=statistics.median(r["http_ms"] for r in warm),
        http_p95_ms=percentile([r["http_ms"] for r in warm], 0.95),
        saved_p50_ms=statistics.median(r["saved_ms"] for r in warm),
        saved_p95_ms=percentile([r["saved_ms"] for r in warm], 0.95),
    )
    (visit / "result.json").write_text(json.dumps(result, indent=2))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("main", "head", "model", "output"):
        p.add_argument("--" + field, type=Path, required=True)
    p.add_argument("--devices", default="0,1", help="One ordinal for single-GPU or two for TP2.")
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--port", type=int, default=32150)
    p.add_argument("--cpu-set", default="0-31,86-117")
    args = p.parse_args()
    devices = args.devices.split(",")
    if (
        len(devices) not in (1, 2)
        or len(set(devices)) != len(devices)
        or not all(d.isdecimal() for d in devices)
    ):
        p.error("--devices must name one or two different CUDA ordinals")
    case = json.loads(Path(__file__).with_name("workload.json").read_text())
    tags = "aa1 aa2 aa3 a1 b1 b2 a2 a3 b3 b4 a4".split()
    visits = {}
    for tag in tags:
        candidate = tag.startswith("b")
        result = measure(
            args.head if candidate else args.main,
            args.output / tag,
            args,
            case,
        )
        if visits and result["gpu_uuids"] != visits["aa1"]["gpu_uuids"]:
            raise ValueError("Physical GPUs changed during the experiment")
        hashes = [r["sha256"] for r in result["samples"]]
        if visits and hashes != [r["sha256"] for r in visits["aa1"]["samples"]]:
            raise ValueError(f"PNG mismatch in {tag}")
        visits[tag] = result
    medians = {tag: r["saved_p50_ms"] for tag, r in visits.items()}
    noise = [medians[tag] for tag in tags[:3]]
    ratios = [
        math.sqrt(medians[b] * medians[c] / (medians[a] * medians[d]))
        for a, b, c, d in (tags[3:7], tags[7:11])
    ]
    print(
        json.dumps(
            dict(
                p50_ms=medians,
                baseline_AA_spread=max(noise) / min(noise) - 1,
                paired_latency_reduction=[1 - r for r in ratios],
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
