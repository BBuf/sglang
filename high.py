"""SenseNova high-quality B1 HTTP client. Start the native SGLang server separately."""

import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import re
import time

import requests
from PIL import Image

MAIN = "9759145300115c5da65c24d0e8b9f43afbf5c413"
PROMPTS = (
    "A red ceramic teapot on a blue linen tablecloth.",
    "A photograph of an old brass telescope beside a wide open wooden window, a notebook with pencil sketches "
    "of the moon, a few folded star maps and a cup of tea on a weathered oak desk. Early morning mist lies "
    "between pine trees on the far hillside. Light passes through a thin curtain and reflects off the polished "
    "brass. Natural colors, fine grain, a quiet mood and a carefully balanced composition.",
)


def check(ok, why):
    if not ok:
        raise ValueError(why)


def payload(p):
    return dict(
        prompt=PROMPTS[p],
        size="512x512",
        seed=1729,
        num_inference_steps=50,
        guidance_scale=4.0,
        generator_device="cuda",
        response_format="b64_json",
        output_format="png",
        output_compression=0,
        n=1,
        quality="high",
        allow_dynamic_batching=False,
    )


def server(log, mode, count, port):
    text = re.sub(r"\x1b\[[0-9;]*m", "", log.read_text(errors="replace"))
    check("Using explicitly specified pipeline: SenseNovaU1Pipeline" in text, "Check the native pipeline")
    bad = r"diffusers backend|Loaded diffusers pipeline|DiffusersAdapterPipeline|capture failed|warmup failed|retrying warmup|signature MISSED|Traceback \(most recent call last\)|/(start|stop)_profile|\[Diffusion BCG\].*(disabled|declined|error|evicted|running eager)"
    check(not re.search(bad, text, re.I), "Check the server log for failures or fallback")
    (args,) = [
        json.JSONDecoder().raw_decode(s.split("server_args: ", 1)[1])[0]
        for s in text.splitlines()
        if "server_args: {" in s
    ]
    graph = mode != "eager"
    required = dict(
        host="127.0.0.1",
        port=port,
        backend="sglang",
        model_id="sensenova/SenseNova-U1.5-8B-MoT",
        num_gpus=1,
        tp_size=1,
        ulysses_degree=1,
        ring_degree=1,
        enable_cfg_parallel=False,
        enable_torch_compile=False,
        enable_breakable_cuda_graph=graph,
        component_residency={"all": "resident"},
        pipeline_class_name="SenseNovaU1Pipeline",
        attention_backend=None,
        component_precisions={},
        allow_cudnn_tf32=True,
        allow_bf16_reduced_precision_reduction=True,
        disable_autocast=False,
        dit_cpu_offload=False,
        text_encoder_cpu_offload=False,
        vae_cpu_offload=False,
        batching_mode="opt-in",
        batching_max_size=1,
        batching_delay_ms=0,
        enable_batching_metrics=True,
        warmup_mode="server" if graph else "off",
    )
    check(all(args[k] == v for k, v in required.items()), "Unexpected server settings")
    if graph:
        warm = dict(
            num_inference_steps=50,
            quality="high",
            prompt=PROMPTS[0],
            guidance_scale=4.0,
            seed=1729,
            num_outputs_per_prompt=1,
        )
        check(
            json.loads(args["warmup_sampling_params"]) == warm
            and args["warmup_steps"] == 3
            and args["warmup_resolutions"] == ["512x512"]
            and "server warmup req (512x512, 50 steps)" in text,
            "Check the high-quality warmup",
        )
    caps = [s for s in text.splitlines() if "[Diffusion BCG] captured " in s]
    check(
        ("warmup captured no breakable CUDA graphs" in text) == (mode == "main-warm"), "Wrong graph control"
    )
    check(len(caps) == int(mode == "paired"), "Unexpected capture count")
    if caps:
        pos = ("tensor", (3, 256), "torch.int64")
        signature = (
            ("hidden_states", ("tensor", (1, 256, 4096), "torch.bfloat16")),
            ("indexes", pos),
            ("negative_indexes", pos),
            ("<request_lora>", None),
        )
        check(
            caps[0].endswith(f"captured 43 segment(s), 3 tensor input(s) for signature {signature}"),
            "Expected the paired graph",
        )
    check(
        text.count("POST /v1/images/generations") == count
        and text.count("Dynamic batch dispatch: requests=1, outputs=1/1, user_max_outputs=1,")
        == count + int(graph),
        "Use a fresh log and a dedicated server",
    )


def png(path):
    raw = path.read_bytes()
    with Image.open(io.BytesIO(raw)) as im:
        check(im.format == "PNG" and im.mode == "RGB" and im.size == (512, 512), "Unexpected image")
        return [hashlib.sha256(raw).hexdigest(), hashlib.sha256(im.tobytes()).hexdigest()]


def sample(args, i):
    p = i % 2
    data = payload(p)
    root = args.directory
    (root / f"{i}-request.json").write_text(json.dumps(data, indent=2) + "\n")
    with requests.Session() as client:
        client.trust_env = False
        sent = time.monotonic_ns()
        reply = client.post(
            f"http://127.0.0.1:{args.port}/v1/images/generations",
            json=data,
            timeout=(10, 1200),
            allow_redirects=False,
        )
        received = time.monotonic_ns()
    check(reply.status_code == 200, f"HTTP {reply.status_code}")
    obj = reply.json()
    (item,) = obj["data"]
    path = root / f"{i}.png"
    path.write_bytes(base64.b64decode(item.pop("b64_json"), validate=True))
    written = time.monotonic_ns()
    check(
        obj["id"]
        and item["revised_prompt"] == data["prompt"]
        and not item.get("file_path")
        and not item.get("url"),
        "Unexpected image response",
    )
    server(args.log, args.mode, i + 1, args.port)
    row = dict(
        index=i,
        prompt=p,
        measured=i >= 2,
        sent=sent,
        received=received,
        written=written,
        http_s=(received - sent) / 1e9,
        saved_s=(written - sent) / 1e9,
        hashes=png(path),
        identity=hashlib.sha256(obj["id"].encode()).hexdigest(),
    )
    (root / f"{i}-result.json").write_text(json.dumps(row, indent=2) + "\n")
    return row


def stats(values):
    x = list(values)
    y = sorted(x)

    def q(f):
        t = f * (len(y) - 1)
        k = int(t)
        return y[k] + (y[min(k + 1, len(y) - 1)] - y[k]) * (t - k)

    return dict(n=len(x), sum=sum(x), mean=sum(x) / len(x), p50=q(0.5), p95=q(0.95), values=x)


def pool(visits):
    rows = [r for v in visits for r in v["rows"][2:]]
    span = sum((v["rows"][-1]["written"] - v["rows"][2]["sent"]) / 1e9 for v in visits)

    def measures(sample):
        return {k: stats(r[k] for r in sample) for k in ("saved_s", "http_s")}

    return dict(
        **measures(rows),
        by_prompt={str(p): measures([r for r in rows if r["prompt"] == p]) for p in (0, 1)},
        requests_per_s=len(rows) / span,
        elapsed_s=span,
        launches=len(visits),
        primes_saved_s=stats(sum(r["saved_s"] for r in v["rows"][:2]) for v in visits),
    )


def compare(visits):
    check(len(visits) in (2, 10), "Supply two AA visits or ten visits in AA ABBA BAAB order")
    hashes, arms, ids = {}, {}, set()
    previous = 0
    for side, v in zip("AAABBABAAB", visits):
        key = (v["revision"], v["mode"])
        check(arms.setdefault(side, key) == key and len(v["rows"]) == 6, "Mixed revisions or modes")
        for i, r in enumerate(v["rows"]):
            check(
                r["index"] == i
                and r["prompt"] == i % 2
                and r["measured"] == (i >= 2)
                and previous < r["sent"] < r["received"] <= r["written"]
                and r["saved_s"] == (r["written"] - r["sent"]) / 1e9
                and r["http_s"] == (r["received"] - r["sent"]) / 1e9
                and r["identity"] not in ids,
                "Duplicate, out-of-order or incomplete visits",
            )
            ids.add(r["identity"])
            previous = r["written"]
            check(hashes.setdefault((key, i % 2), r["hashes"]) == r["hashes"], "Unstable repeated image")

    def delta(pairs, noise=False):
        out = {}
        for name, p in (("saved", None), ("short", 0), ("long", 1)):
            for k, suffix in (("saved_s", ""), ("http_s", "_http")):
                a, b = [
                    sum(v[j]["rows"][i][k] for v in pairs for i in range(2, 6) if p is None or i % 2 == p)
                    for j in (0, 1)
                ]
                out[name + suffix] = abs(a - b) / min(a, b) if noise else 1 - b / a
        out["http_s"] = out.pop("saved_http")
        times = [(a["rows"][i]["saved_s"], b["rows"][i]["saved_s"]) for a, b in pairs for i in range(2, 6)]
        if noise:
            out["jitter"] = max(abs(x - y) / min(x, y) for x, y in times)
        else:
            out["speedup"] = 1 / (1 - out["saved"])
            out["request_speedups"] = stats(x / y for x, y in times)
        return out

    noise = delta([visits[:2]], True)
    bound = max(noise[k] for k in ("saved", "short", "long"))
    result = dict(arms=arms, noise=noise, noise_bound=bound, AA=pool(visits[:2]))
    if len(visits) == 10:
        head, graph = arms["B"]
        check(
            graph == "paired" and head != MAIN and arms["A"] in ((head, "eager"), (MAIN, "main-warm")),
            "Compare the paired PR against PR eager or warmed main",
        )
        pairs = [(visits[i], visits[j]) for i, j in ((2, 3), (5, 4), (7, 6), (8, 9))]
        a, b = zip(*pairs)
        total = delta(pairs)
        blocks = [delta(pairs[:2]), delta(pairs[2:])]
        matched = [delta([p]) for p in pairs]
        result.update(
            A=pool(a),
            B=pool(b),
            pooled=total,
            blocks=blocks,
            matched=matched,
            timing_only=(
                total["saved"] >= 0.015
                and min(total["saved"], *(g["saved"] for g in blocks)) > bound
                and min(g["saved"] for g in matched) > 0
                and min(total["short"], total["long"]) > 0
            ),
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest="action", required=True)
    run = command.add_parser("visit", help="Send six requests to a fresh, ready local server")
    run.add_argument("directory", type=Path)
    run.add_argument("--mode", choices=("eager", "main-warm", "paired"), required=True)
    run.add_argument("--revision", required=True)
    run.add_argument("--log", type=Path, required=True)
    run.add_argument("--port", type=int, default=30000)
    command.add_parser("compare", help="Pool visits in launch order").add_argument(
        "folders", type=Path, nargs="+"
    )
    args = parser.parse_args()
    if args.action == "visit":
        check(0 < args.port <= 65535 and re.fullmatch("[0-9a-f]{40}", args.revision), "Check port and commit")
        if args.mode != "eager":
            check(
                (args.mode == "main-warm") == (args.revision == MAIN), "Use main-warm for the pinned baseline"
            )
        server(args.log, args.mode, 0, args.port)
        args.directory.mkdir()
        rows = [sample(args, i) for i in range(6)]
        check(
            rows[0]["hashes"][1] != rows[1]["hashes"][1]
            and all(r["hashes"] == rows[i % 2]["hashes"] for i, r in enumerate(rows)),
            "Prompt collision or drift",
        )
        record = dict(mode=args.mode, revision=args.revision, rows=rows)
        (args.directory / "visit.json").write_text(json.dumps(record, indent=2) + "\n")
        result = pool([record])
    else:
        visits = []
        for folder in args.folders:
            visit = json.loads((folder / "visit.json").read_text())
            for i, r in enumerate(visit["rows"]):
                check(
                    png(folder / f"{i}.png") == r["hashes"]
                    and json.loads((folder / f"{i}-request.json").read_text()) == payload(i % 2)
                    and json.loads((folder / f"{i}-result.json").read_text()) == r,
                    "Changed visit files",
                )
            visits.append(visit)
        result = compare(visits)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
