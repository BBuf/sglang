"""Reproduce a single SGLang Qwen-Image 2.1 Turbo edit visit on localhost.

Print exact service arguments by default. --send requires a fresh, already
running matching service and a shared local output directory. The full study
uses a separate fresh process for each A/A and ABBA visit.
"""

import argparse
import base64
import hashlib
import json
import math
import os
from pathlib import Path
import time

MODEL = "Qwen/Qwen-Image-2.1-Turbo"
REVISION = "fc13ba1986fcb905854dc8de2f52eee395f49b5b"
PIPELINE = "QwenImage21Pipeline"
REFERENCE = "e3ef31ce2bf5f9a6f45c13f65b4728a87cc767cbcc8f0313aa1a4c8014dae85d"
MAIN = "66b325374820e6c51d29c2c3287b9f0705c5e92e"
HEAD = {"prefix": "f4e01fdd1991573c2e6788e73b586c27ea2a9f8e"}
PROMPTS = (
    "Recolor the left black mug cobalt blue and keep its lettering intact.",
    "Change the black mug at the left edge of the wooden podcast desk to cobalt blue. "
    "Keep its three lines of lettering, handle, shape, highlights, and shadows. "
    "Leave the right mug, both hosts, the microphones, the wooden sign, and the studio lighting unchanged.",
)


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def fields(i, outputs=None):
    request = dict(
        prompt=PROMPTS[i % 2],
        negative_prompt="",
        seed=1101,
        guidance_scale=1.0,
        num_inference_steps=8,
        model=MODEL,
        size="1024x1024",
        n=1,
        generator_device="cpu",
        output_format="png",
        response_format="b64_json",
        output_compression=0,
        quality="lossless",
    )
    if i == 0 and outputs is not None:
        request["perf_dump_path"] = str(outputs / "r0-00-short.json")
    return request


def service(candidate, model_path, reference, outputs, port):
    need(candidate in HEAD and 1024 <= port <= 65135, "mode or port")
    args = [
        "-m",
        "sglang.cli.main",
        "serve",
        "--model-path",
        str(model_path),
        "--model-id",
        MODEL,
        "--pipeline-class-name",
        PIPELINE,
        "--backend",
        "sglang",
        "--num-gpus",
        "1",
        "--tp-size",
        "1",
        "--ulysses-degree",
        "1",
        "--component-residency",
        "all=resident",
        "--enable-torch-compile",
        "false",
    ]
    args += [
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--scheduler-port",
        str(port + 200),
        "--master-port",
        str(port + 400),
        "--output-path",
        str(outputs),
    ]
    warm = dict(
        quality="lossless",
        guidance_scale=1.0,
        negative_prompt="",
        num_outputs_per_prompt=1,
        image_path=[str(reference)],
        prompt=PROMPTS[0],
        num_inference_steps=8,
        generator_device="cpu",
        seed=1101,
    )
    args += [
        "--bcg-text-buckets",
        "5120",
        "--enable-breakable-cuda-graph",
        "true",
        "--warmup-mode",
        "server",
        "--warmup-resolutions",
        "1024x1024",
        "--warmup-steps",
        "8",
        "--warmup-sampling-params",
        json.dumps(warm, separators=(",", ":")),
    ]
    return args


def check_card(card):
    (entry,) = card["data"]
    need(
        entry["id"] == MODEL
        and entry["pipeline_class"] == PIPELINE
        and entry["num_gpus"] == 1
        and entry["dit_precision"] == entry["vae_precision"] == "bf16",
        "unexpected service",
    )


def stats(clocks):
    warm = len(clocks) // 3
    need(warm in (12, 32) and len(clocks) == warm * 3, "request count")
    for i, (start, received, saved) in enumerate(clocks):
        need(
            all(type(t) is int for t in (start, received, saved))
            and 0 < start < received <= saved
            and (not i or start >= clocks[i - 1][2]),
            "bad clocks",
        )

    def pct(v, q):
        x = (len(v) - 1) * q
        j = math.floor(x)
        return v[j] + (v[j + 1] - v[j]) * (x - j)

    wall = (clocks[-1][2] - clocks[warm][0]) / 1e9
    data = dict(
        steady_window_s=wall,
        warmup_window_s=(clocks[warm - 1][2] - clocks[0][0]) / 1e9,
        throughput_rps=2 * warm / wall,
        images_per_second=2 * warm / wall,
        requests=2 * warm,
        images=2 * warm,
    )
    for k, n in (("http", 1), ("saved", 2)):
        values = sorted((c[n] - c[0]) / 1e6 for c in clocks[warm:])
        data[k + "_p50_ms"] = pct(values, 0.5)
        data[k + "_p95_ms"] = pct(values, 0.95)
    return data


def visit(a, session):
    ref = a.reference.read_bytes()
    need(hashlib.sha256(ref).hexdigest() == REFERENCE, "reference bytes changed")
    need(not (a.outputs / "r0-00-short.json").exists(), "use a fresh service")
    a.client.mkdir(parents=True)
    paths = [
        a.client / f"r0/{i:02}-{'long' if i%2 else 'short'}/0.png" for i in range(a.steady * 3 // 2)
    ]
    for path in paths:
        path.parent.mkdir(parents=True)
    base = f"http://127.0.0.1:{a.port}/v1"
    session.trust_env = False
    card = session.get(base + "/models", timeout=30, allow_redirects=False)
    need(card.status_code == 200, "model list failed")
    check_card(card.json())
    rows = []
    for i, path in enumerate(paths):
        payload = fields(i, a.outputs)
        start = time.perf_counter_ns()
        reply = session.post(
            base + "/images/edits",
            data=payload,
            files={"image": ("reference.png", ref, "image/png")},
            timeout=900,
            allow_redirects=False,
        )
        received = time.perf_counter_ns()
        need(200 <= reply.status_code < 300, "edit failed")
        doc = reply.json()
        (item,) = doc["data"]
        path.write_bytes(base64.b64decode(item.pop("b64_json"), validate=True))
        saved = time.perf_counter_ns()
        rows.append(dict(clocks=(start, received, saved), request=payload, response=doc))
    (a.client / "samples.json").write_text(json.dumps(rows, indent=2))
    perf = json.loads((a.outputs / "r0-00-short.json").read_bytes())
    need(
        perf["commit_hash"] == (MAIN if a.arm == "main" else HEAD[a.candidate])
        and perf["request_id"] == rows[0]["response"]["id"],
        "source or first request changed",
    )
    ids = set()
    images = {}
    for i, (row, path) in enumerate(zip(rows, paths, strict=True)):
        rid = row["response"]["id"]
        need(
            rid not in ids and len(rid) == 36 and all(x in "0123456789abcdef-" for x in rid),
            "request ID",
        )
        ids.add(rid)
        (item,) = row["response"]["data"]
        server = a.outputs / (rid + ".png")
        blob = path.read_bytes()
        need(
            item["revised_prompt"] == PROMPTS[i % 2]
            and item["file_path"] == str(server)
            and not server.is_symlink()
            and server.read_bytes() == blob,
            "delivery mismatch",
        )
        need(
            blob[:8] == b"\x89PNG\r\n\x1a\n" and blob[16:26] == bytes.fromhex("00000400000004000806"),
            "expected 1024² RGBA",
        )
        h = hashlib.sha256(blob).hexdigest()
        need(images.setdefault(i % 2, h) == h, "repeated output changed")
    need(images[0] != images[1], "prompts produced identical images")
    return dict(
        commit=perf["commit_hash"],
        short_sha256=images[0],
        long_sha256=images[1],
        metrics=stats([row["clocks"] for row in rows]),
    )


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("candidate", choices=HEAD)
    p.add_argument("arm", choices=("main", "head"))
    for k in ("model_path", "reference", "outputs", "client"):
        p.add_argument(k, type=Path)
    p.add_argument("--port", type=int, default=32150)
    p.add_argument("--steady", type=int, choices=(24, 64), default=24)
    p.add_argument("--send", action="store_true")
    a = p.parse_args()
    a.model_path, a.reference, a.outputs, a.client = [
        k.resolve() for k in (a.model_path, a.reference, a.outputs, a.client)
    ]
    args = service(a.candidate, a.model_path, a.reference, a.outputs, a.port)
    if not a.send:
        print(
            json.dumps(
                dict(
                    argv=["python3", *args],
                    revision=REVISION,
                    reference_sha256=REFERENCE,
                    commit=MAIN if a.arm == "main" else HEAD[a.candidate],
                    warmup=a.steady // 2,
                    steady=a.steady,
                )
            )
        )
        return
    import requests

    with requests.Session() as session:
        print(json.dumps(visit(a, session)))


if __name__ == "__main__":
    main()
