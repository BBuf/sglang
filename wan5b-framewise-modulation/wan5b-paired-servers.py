"""Run three A/A visits followed by two independent native Wan 5B A-B-B-A blocks."""
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import signal
from statistics import median
import subprocess
import sys
import time

import requests


def load_client():
    path = Path(__file__).with_name("wan5b-frame-mod-benchmark.py")
    spec = importlib.util.spec_from_file_location("wan_client", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def visit(args, client, checkout, label):
    path = args.output / label
    path.mkdir()
    sha = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
    subprocess.run(["git", "-C", str(checkout), "diff", "--quiet", "HEAD", "--"], check=True)
    env = dict(os.environ, PYTHONPATH=str(checkout.resolve() / "python"), CUDA_DEVICE_ORDER="PCI_BUS_ID",
               CUDA_VISIBLE_DEVICES=args.device, OMP_NUM_THREADS="8")
    uuid = subprocess.check_output([sys.executable, "-c",
        "import torch; assert torch.cuda.device_count() == 1; print(torch.cuda.get_device_properties(0).uuid)"],
        env=env, text=True).strip()
    url = f"http://127.0.0.1:{args.port}"
    server_output = (path / "server-output").resolve()
    cmd = ["taskset", "-c", args.cpus, "sglang", "serve", "--model-path", str(args.model.resolve()),
           "--model-id", "Wan-AI/Wan2.2-TI2V-5B-Diffusers", "--pipeline-class-name", "WanPipeline",
           "--backend", "sglang", "--num-gpus", "1", "--tp-size", "1", "--ulysses-degree", "1",
           "--vae-precision", "bf16", "--component-residency", "all=resident", "--warmup-mode", "off",
           "--enable-breakable-cuda-graph", "false", "--enable-torch-compile", "false",
           "--host", "127.0.0.1", "--port", str(args.port), "--scheduler-port", str(args.port+200),
           "--master-port", str(args.port+400), "--output-path", str(server_output)]
    with (path / "server.log").open("w") as log, requests.Session() as session:
        start = time.monotonic()
        process = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while time.monotonic()-start < 600:
                if process.poll() is not None:
                    raise RuntimeError(f"Server stopped during startup. See {log.name}")
                try:
                    response = session.get(url+"/v1/models", timeout=3)
                    if response.ok and response.json().get("data"):
                        info, = response.json()["data"]
                        if info["pipeline_class"] != "WanPipeline" or info["num_gpus"] != 1:
                            raise RuntimeError("Unexpected native server")
                        break
                except requests.RequestException:
                    pass
                time.sleep(1)
            else:
                raise TimeoutError("Server readiness")
            ready_s = time.monotonic()-start
            rows = []
            for i, name in enumerate(("short", "short", "long", "short", "long")):
                sample = (path / f"{i:02}-{name}").resolve()
                row = client.run(session, url, name, args.reference, sample, server_output)
                perf = json.loads((sample / "perf.json").read_text())
                if perf["commit_hash"] != sha:
                    raise ValueError("Wrong serving checkout")
                row["frames_sha256"] = hashlib.sha256((sample / "framehash.txt").read_bytes()).hexdigest()
                rows.append(row)
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
    result = dict(commit=sha, physical_gpu=uuid, command=cmd, ready_s=ready_s, samples=rows,
                  p50={k:median(r[k] for r in rows[1:]) for k in ("elapsed_saved_s","elapsed_http_s")})
    client.write_json(path / "visit.json", result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("main", "head", "model", "reference", "output"):
        p.add_argument("--"+arg, type=Path, required=True)
    p.add_argument("--device", default="0")
    p.add_argument("--cpus", default="0-31")
    p.add_argument("--port", default=32150, type=int)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    client = load_client()
    results = {}
    for label in ("aa1","aa2","aa3","a1","b1","b2","a2","a3","b3","b4","a4"):
        value = visit(args, client, args.head if label.startswith("b") else args.main, label)
        results[label] = value
        ref = results["aa1"]
        assert value["physical_gpu"] == ref["physical_gpu"]
        assert [(r["sha256"],r["frames_sha256"]) for r in value["samples"]] == [(r["sha256"],r["frames_sha256"]) for r in ref["samples"]]
    report = {}
    for k in ("elapsed_saved_s","elapsed_http_s"):
        times = {label:row["p50"][k] for label,row in results.items()}
        aa = [times[k] for k in ("aa1","aa2","aa3")]
        report[k] = dict(main_aa_spread=max(aa)/min(aa)-1, reductions=[
            1-math.sqrt(times[b]*times[c]/(times[a]*times[d]))
            for a,b,c,d in (("a1","b1","b2","a2"),("a3","b3","b4","a4"))])
    client.write_json(args.output / "paired.json", report)
    print(json.dumps(report, indent=2))
