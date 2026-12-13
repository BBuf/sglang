"""Run one native SGLang visit or compare a sequence of saved visits."""

import argparse
import base64
import hashlib
import io
import json
import math
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import requests
from PIL import Image

MAIN = "9759145300115c5da65c24d0e8b9f43afbf5c413"
PRE = "5e7b1587c7d69849a8c5b5f40420ab1cdf2bced9"
HEAD = "bd3b505b3c721fed81bfc76c54cdeb229198ded9"
PRE_PATCH_SHA256 = "f9c0cd2299b0811e665de8803ff21216163aebe840e99a496545e1aeb2201efc"
MODEL_ID = "OpenMOSS-Team/MOSS-Image-Base"
MODEL_REV = "85975793d8b3d432f1b6e27f352abaa4c2a4c0d3"
ORDER = "aa" + "abba" + "baab"
GROUPS = {
    "pre": ((MAIN, "eager"), (PRE, "eager")),
    "clean": ((PRE, "eager"), (HEAD, "eager")),
    "baseline": ((MAIN, "eager"), (HEAD, "eager")),
    "strong": ((MAIN, "bcg2"), (HEAD, "eager")),
}
SCHEDULE = (0, 1, 0) + (0, 1) * 3
# (PNG bytes, decoded RGB pixels) SHA-256 for each main prompt.
REFERENCE = (
    (
        "027963e09f61772f3199c588b113bdaaf6cfb7c4f2cec470f1e2a4c7ab5b6427",
        "857a46a2e90402e2ff53ed76401e57f19432dda897247cc3bf108bcc301d3c6b",
    ),
    (
        "672bc5053e4520f9d6b76860500d37a4edb58a0a7452e45f70e23b9726f69c44",
        "8898de3ce057058429092243036d5917d5a7acb30a625511b8744f60ebfed1d6",
    ),
)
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
        guidance_scale=3,
        negative_prompt="",
        generator_device="cpu",
        response_format="b64_json",
        output_format="png",
        output_compression=0,
        n=1,
        quality="lossless",
    )


def dump(path, data):
    with path.open("x") as f:
        f.write(json.dumps(data, indent=2, allow_nan=False) + "\n")


def load(path):
    return json.loads(path.read_bytes())


def arm(group, slot):
    check(1 <= slot <= 10, "Slot must be 1 through 10")
    return GROUPS[group][1 if ORDER[slot - 1] == "b" else 0]


def warm(p):
    return dict(
        num_inference_steps=50,
        quality="lossless",
        prompt=PROMPTS[p].replace("brass", "silver"),
        guidance_scale=3,
        negative_prompt="",
        num_outputs_per_prompt=1,
    )


def command(cli, model, mode, port):
    graph = mode == "bcg2"
    cmd = [str(cli), "serve", "--model-type", "diffusion", "--model-path", str(model), "--model-id", MODEL_ID]
    cmd += (
        "--pipeline-class-name MOSSImagePipeline --backend sglang --num-gpus 1 "
        "--component-residency all=resident --tp-size 1 --ulysses-degree 1 --ring-degree 1 "
        "--enable-cfg-parallel false"
    ).split()
    cmd += ["--warmup-mode", "server" if graph else "off", "--enable-torch-compile", "false"]
    cmd += ["--enable-breakable-cuda-graph", str(graph).lower(), "--output-path", ""]
    if graph:
        cmd += "--warmup-resolutions 512x512 --warmup-steps 3 --warmup-sampling-params".split()
        cmd += [
            json.dumps(warm(0)),
            "--bcg-extra-warmup-sampling-params",
            json.dumps(warm(1)),
            "--bcg-text-buckets",
            "256",
        ]
    return cmd + ["--host", "127.0.0.1", "--port", str(port)]


def check_source(path, rev):
    def git(*args):
        return subprocess.check_output(["git", "-C", path, *args], text=True).strip()

    actual = git("rev-parse", "HEAD")
    if rev == PRE and actual == MAIN:
        patch = Path(os.environ["PRE_PATCH"]).resolve(strict=True)
        check(hashlib.sha256(patch.read_bytes()).hexdigest() == PRE_PATCH_SHA256, "Prototype patch hash")
        git("apply", "--reverse", "--check", str(patch))
        root = "python/sglang/multimodal_gen/"
        pins = {
            "runtime/models/dits/moss_image.py": "a4bd63d7a321488908635b1be904279eea884bfbf0a729ad798c731340a97d8f",
            "runtime/pipelines_core/stages/model_specific_stages/moss_image.py": "da1f5e66d70def48d3cb581ddcdca2fc75e20753194c3983282dd93009f67925",
            "test/unit/test_moss_image.py": "693aed17df36ac74d90b1679b0296978b60a0ee95175c4f9b868b3dd24bb102f",
        }
        check(
            set(git("diff", "--name-only", "HEAD").splitlines()) == {root + k for k in pins}
            and all(hashlib.sha256((path / root / k).read_bytes()).hexdigest() == v for k, v in pins.items()),
            "Unexpected patch contents",
        )
        return PRE_PATCH_SHA256
    check(actual == rev and not git("diff", "--name-only", "HEAD"), "Wrong revision or dirty checkout")
    return actual


def native(path):
    text = re.sub(r"\x1b\[[0-9;]*m", "", path.read_text(errors="replace"))
    check(
        "Using explicitly specified pipeline: MOSSImagePipeline" in text
        and not re.search(
            r"capture failed|signature MISSED|warmup failed|retrying warmup|Traceback \(most recent call last\)|/(start|stop)_profile|Metrics dumped to:|\[Diffusion BCG\].*(disabled|running eager)",
            text,
            re.I,
        ),
        "Check native pipeline, warmup and profiling flags",
    )
    return text


def server(path, model, mode):
    text = native(path)
    graph = mode == "bcg2"
    expected = dict(
        model_path=model,
        model_id=MODEL_ID,
        pipeline_class_name="MOSSImagePipeline",
        backend="sglang",
        num_gpus=1,
        tp_size=1,
        ulysses_degree=1,
        ring_degree=1,
        enable_cfg_parallel=False,
        component_residency={"all": "resident"},
        component_precisions={},
        attention_backend=None,
        batching_mode="dynamic",
        batching_max_size=1,
        batching_delay_ms=0,
        enable_torch_compile=False,
        enable_breakable_cuda_graph=graph,
        warmup_mode="server" if graph else "off",
        warmup_steps=3 if graph else 1,
        warmup_resolutions=["512x512"] if graph else None,
        bcg_text_buckets=[256] if graph else None,
    )
    records = re.findall(r"server_args: (\{[^\n]+\})", text)
    check(records, "Missing server settings")
    for line in records:
        args = json.loads(line)
        check(all(args[k] == v for k, v in expected.items()) and not args["output_path"], "Effective settings")
    posts = re.findall(r'POST /v1/images/(\w+) HTTP/[\d.]+" (\d+)', text)
    check(
        posts == [("generations", "200")] * 9 and text.count("[MOSSImageDenoisingStage] finished in ") == 9,
        "Expected nine responses",
    )
    captures = [
        s[s.index("[Diffusion BCG] captured ") :] for s in text.splitlines() if "[Diffusion BCG] captured " in s
    ]
    warmups = {}
    for i, sec in re.findall(
        r"Warmup requests:[^\n]*?\|\s+(\d+)/2 [^\n]*?512x512, 50 steps[^\n]*?last=([\d.]+)s", text
    ):
        warmups[int(i)] = float(sec)
    if graph:
        check(
            len(captures) == 4
            and hashlib.sha256("\n".join(captures).encode()).hexdigest()
            == "b5decba7d54115b0c305850eefc9bf85714b4c15ad17f2c6ab26a150243b2016",
            "Expected four main graph signatures with 43, 43, 42, 43 segments",
        )
        check(
            set(warmups) == {1, 2}
            and text.rindex("[Diffusion BCG] captured ")
            < text.index("Warmup requests: 100%")
            < text.index("POST /v1/images/generations"),
            "Unexpected warmup order",
        )
    else:
        check(not captures and "Warmup requests:" not in text, "Unexpected eager warmup")
    return [warmups[i] for i in sorted(warmups)]


def frame(path):
    raw = path.read_bytes()
    with Image.open(io.BytesIO(raw)) as im:
        check(im.format == "PNG" and im.mode == "RGB" and im.size == (512, 512), "Image metadata")
        return dict(
            file=path.name,
            bytes=len(raw),
            mode=im.mode,
            sha256=hashlib.sha256(raw).hexdigest(),
            pixels=hashlib.sha256(im.tobytes()).hexdigest(),
        )


def sample(folder, i, url, client):
    p = SCHEDULE[i]
    data = payload(p)
    dump(folder / f"{i:03}-request.json", data)
    start = time.time_ns()
    sent = time.monotonic_ns()
    reply = client.post(url + "/v1/images/generations", json=data, timeout=1200)
    received = time.monotonic_ns()
    http = (received - sent) / 1e9
    response_ns = time.time_ns()
    if not reply.ok:
        (folder / f"{i:03}-error.txt").write_text(reply.text[:8192])
        reply.raise_for_status()
    obj = reply.json()
    (item,) = obj["data"]
    content = base64.b64decode(item.pop("b64_json"), validate=True)
    path = folder / "out" / f"{i:03}-0.png"
    path.write_bytes(content)
    written = time.monotonic_ns()
    native(folder / "server.log")
    check(
        not reply.history
        and obj["id"]
        and item["revised_prompt"] == data["prompt"]
        and not item.get("file_path")
        and not item.get("url"),
        "Unexpected image response",
    )
    image = frame(path)
    record = dict(
        index=i,
        prompt=p,
        seed=1729,
        start_ns=start,
        response_ns=response_ns,
        saved_ns=start + written - sent,
        sent=sent,
        received=received,
        written=written,
        http_s=http,
        saved_s=(written - sent) / 1e9,
        headers={k: v for k, v in reply.headers.items() if k.lower() not in ("authorization", "set-cookie")},
        response=obj,
        outputs=[image],
    )
    dump(folder / f"{i:03}-result.json", record)
    print(i, p, round(record["saved_s"], 4), image["sha256"][:16], flush=True)
    return record


def wait_ok(client, proc, url, deadline):
    while time.monotonic() < deadline:
        check(proc.poll() is None, "Server exited early")
        try:
            if client.get(url, timeout=3).ok:
                return time.monotonic()
        except requests.RequestException:
            pass
        time.sleep(0.25)
    raise TimeoutError(url)


def visit(folder, group, slot, gpu, port):
    import pynvml as nv

    revision, mode = arm(group, slot)
    checkout = Path(os.environ[{MAIN: "MAIN_DIR", HEAD: "HEAD_DIR", PRE: "PRE_DIR"}[revision]]).resolve(
        strict=True
    )
    source = check_source(checkout, revision)
    model = Path(os.environ["MODEL"]).resolve(strict=True)
    check(
        all(
            (model / k).is_file()
            for k in (
                "model_index.json",
                "transformer/config.json",
                "text_encoder/config.json",
                "vae/config.json",
            )
        ),
        "Model metadata",
    )
    if model.parent.name == "snapshots":
        check(model.name == MODEL_REV, "Wrong snapshot revision")
    cli = Path(sys.executable).parent / "sglang"
    check(cli.is_file() and model.is_dir() and gpu >= 0 and 0 < port < 65536, "Check installation and options")
    cmd = command(cli, model, mode, port)
    excluded = (
        "PYTHON",
        "SGLANG_",
        "TORCH_PROFILER",
        "NSYS_",
        "CUPTI_",
        "LD_PRELOAD",
    )
    clean = {k: v for k, v in os.environ.items() if not k.startswith(excluded)}
    env = dict(
        clean,
        PYTHONPATH=str(checkout / "python"),
        CUDA_VISIBLE_DEVICES=str(gpu),
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="4",
        PYTHONUNBUFFERED="1",
        SGLANG_DIFFUSION_SYNC_STAGE_PROFILING="0",
    )
    env.pop("FLASHINFER_DISABLE_VERSION_CHECK", None)
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", port))
    url = f"http://127.0.0.1:{port}"
    folder.mkdir(parents=True)
    (folder / "out").mkdir()
    nv.nvmlInit()
    device = nv.nvmlDeviceGetHandleByIndex(gpu)

    uuid = nv.nvmlDeviceGetUUID(device)
    if isinstance(uuid, bytes):
        uuid = uuid.decode()

    def idle():
        # Driver-reserved memory in the NVML samples can remain nonzero even when idle.
        info = subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                str(gpu),
                "--query-gpu=uuid,memory.used,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
        check(
            [v.strip() for v in info.split(",")] == [uuid, "0", "0"]
            and not nv.nvmlDeviceGetComputeRunningProcesses(device),
            "Expected an idle GPU",
        )

    idle()
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import pathlib,sglang,sys\n"
            "if pathlib.Path(sglang.__file__).resolve().parents[2] != pathlib.Path(sys.argv[1]): "
            "raise ValueError('SGLang import mismatch')",
            str(checkout),
        ],
        env=env,
        cwd=checkout,
        check=True,
    )
    setup = dict(
        group=group,
        slot=slot,
        revision=revision,
        mode=mode,
        source=source,
        port=port,
        command=cmd,
        gpu_uuid=uuid,
        cpus=sorted(os.sched_getaffinity(0)),
    )
    dump(folder / "launch.json", setup)
    done = threading.Event()
    samples = []

    def monitor():
        while not done.is_set():
            pids = (
                sorted(t.pid for t in nv.nvmlDeviceGetComputeRunningProcesses(device))
                if len(samples) % 2 == 0
                else None
            )
            samples.append([time.time_ns(), nv.nvmlDeviceGetMemoryInfo(device).used, pids])
            done.wait(0.1)

    def check_family(root):
        ids = {p.pid for p in nv.nvmlDeviceGetComputeRunningProcesses(device)}
        check(len(ids) == 2 and root in ids, "Expected a server and one worker")
        for pid in ids:
            check(os.sched_getaffinity(pid) <= set(setup["cpus"]), "CPU affinity changed")
            while pid != root:
                pid = int(re.search(r"^PPid:\s*(\d+)", Path(f"/proc/{pid}/status").read_text(), re.M)[1])
                check(pid > 1, "Unrelated GPU user")
        return ids

    worker = threading.Thread(target=monitor, daemon=True)
    worker.start()
    try:
        log = folder / "server.log"
        with log.open("x") as f, requests.Session() as client:
            client.trust_env = False
            t0 = time.monotonic()
            proc = subprocess.Popen(
                cmd, cwd=checkout, env=env, stdout=f, stderr=subprocess.STDOUT, start_new_session=True
            )
            try:
                live = wait_ok(client, proc, url + "/liveness", t0 + 900)
                ready = wait_ok(client, proc, url + "/health", t0 + 1200)
                dump(folder / "startup.json", dict(live_s=live - t0, ready_s=ready - t0))
                native(log)
                ids = check_family(proc.pid)
                for i in range(9):
                    sample(folder, i, url, client)
                check(
                    proc.poll() is None and worker.is_alive() and check_family(proc.pid) == ids,
                    "Server or sampler changed",
                )
            finally:
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGTERM)
                    try:
                        proc.wait(25)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGKILL)
                        proc.wait(10)
    finally:
        done.set()
        worker.join()
        dump(folder / "memory.json", samples)
        time.sleep(5)
        try:
            idle()
        finally:
            nv.nvmlShutdown()
    dump(folder / "complete.json", read_visit(folder, group, slot))


def peak(samples, rows):
    stamps = [r[0] for r in samples]
    check(
        stamps
        and stamps[0] < rows[0]["start_ns"]
        and stamps[-1] > rows[-1]["saved_ns"]
        and all(0 < b - a < 2_000_000_000 for a, b in zip(stamps, stamps[1:])),
        "Monitoring gap",
    )
    serving = {
        tuple(ids)
        for t, _, ids in samples
        if ids is not None and rows[0]["start_ns"] <= t <= rows[-1]["saved_ns"]
    }
    check(
        len(serving) == 1
        and len(next(iter(serving))) == 2
        and all(ids is None or set(ids) <= set(next(iter(serving))) for _, _, ids in samples)
        and all(any(ids and row["start_ns"] <= t <= row["saved_ns"] for t, _, ids in samples) for row in rows),
        "GPU process change",
    )
    return max(x[1] for x in samples)


def read_visit(folder, group, slot):
    a = load(folder / "launch.json")
    revision, mode = arm(group, slot)
    check((a["group"], a["slot"], a["revision"], a["mode"]) == (group, slot, revision, mode), "Unexpected arm")
    check(a["source"] == revision or (revision == PRE and a["source"] == PRE_PATCH_SHA256), "Revision mismatch")
    cmd = a["command"]
    check(cmd == command(cmd[0], cmd[cmd.index("--model-path") + 1], mode, a["port"]), "Launch changed")
    warms = server(folder / "server.log", cmd[cmd.index("--model-path") + 1], mode)
    check(
        len(list(folder.glob("*-result.json"))) == len(list(folder.glob("*-request.json"))) == 9
        and len(list((folder / "out").iterdir())) == 9,
        "Unexpected files",
    )
    rows = []
    for i in range(9):
        row = load(folder / f"{i:03}-result.json")
        check(
            load(folder / f"{i:03}-request.json") == payload(SCHEDULE[i])
            and row["seed"] == 1729
            and row["index"] == i
            and row["prompt"] == SCHEDULE[i],
            "Request changed",
        )
        sent, received, written = (row[k] for k in ("sent", "received", "written"))
        check(
            sent < received <= written
            and row["start_ns"] < row["response_ns"]
            and (not rows or rows[-1]["written"] < sent)
            and row["http_s"] == (received - sent) / 1e9
            and row["saved_s"] == (written - sent) / 1e9
            and row["saved_ns"] == row["start_ns"] + written - sent,
            "Inconsistent clocks",
        )
        image = frame(folder / "out" / f"{i:03}-0.png")
        (item,) = row["response"]["data"]
        check(
            row["outputs"] == [image]
            and row["response"]["id"]
            and not item.get("file_path")
            and not item.get("url")
            and "b64_json" not in item
            and item["revised_prompt"] == PROMPTS[SCHEDULE[i]],
            "Image or request ID",
        )
        rows.append(
            dict(
                index=i,
                prompt=SCHEDULE[i],
                measured=i >= 3,
                id=row["response"]["id"],
                **image,
                **{k: row[k] for k in ("sent", "written", "start_ns", "saved_ns", "saved_s", "http_s")},
            )
        )
    check(
        rows[0]["pixels"] != rows[1]["pixels"]
        and all(r["sha256"] == rows[SCHEDULE[i]]["sha256"] for i, r in enumerate(rows)),
        "Prompt collision or unstable output",
    )
    startup = load(folder / "startup.json")
    check(0 < startup["live_s"] <= startup["ready_s"] < 1205, "Invalid startup timing")
    return dict(
        label=f"{slot:02}{ORDER[slot-1]}",
        side=ORDER[slot - 1],
        revision=revision,
        source=a["source"],
        mode=mode,
        rows=rows,
        span_s=(rows[-1]["saved_ns"] - rows[3]["start_ns"]) / 1e9,
        startup=startup,
        server=dict(warmup_s=warms, warmup_last_s=warms[-1] if warms else None),
        board=dict(peak_sample_bytes=peak(load(folder / "memory.json"), rows)),
        settings=[a["gpu_uuid"], a["cpus"], a["port"], cmd[0], cmd[5]],
    )


def stats(xs):
    x = list(xs)
    check(x and all(math.isfinite(v) and v >= 0 for v in x), "invalid metric")
    sx = sorted(x)

    def q(p):
        z = p * (len(x) - 1)
        i = int(z)
        return sx[i] + (sx[min(i + 1, len(x) - 1)] - sx[i]) * (z - i)

    return dict(n=len(x), sum=math.fsum(x), mean=math.fsum(x) / len(x), p50=q(0.5), p95=q(0.95), values=x)


def pool(runs):
    z = [x for r in runs for x in r["rows"] if x["measured"]]
    span = sum(r["span_s"] for r in runs)

    def measures(rows):
        return {k: stats(x[k] for x in rows) for k in ("saved_s", "http_s")}

    return dict(
        **measures(z),
        by_prompt={str(p): measures([x for x in z if x["prompt"] == p]) for p in (0, 1)},
        requests_per_s=len(z) / span,
        elapsed_s=span,
        launches=len(runs),
        primes_saved_s=stats(sum(x["saved_s"] for x in r["rows"] if not x["measured"]) for r in runs),
        peak_sample_bytes=max(r["board"]["peak_sample_bytes"] for r in runs),
        startup_live_s=stats(r["startup"]["live_s"] for r in runs),
        startup_ready_s=stats(r["startup"]["ready_s"] for r in runs),
        warmup_last_s=[r["server"]["warmup_last_s"] for r in runs],
    )


def contrast(pairs, noise=False):
    def fraction(x, y):
        return abs(x - y) / min(x, y) if noise else 1 - y / x

    data = []
    for a, b in pairs:
        for x, y in zip(a["rows"], b["rows"], strict=True):
            if not x["measured"]:
                continue
            check(
                y["measured"] and x["index"] == y["index"] and x["prompt"] == y["prompt"],
                "request pairing",
            )
            data.append((x, y))
    out = {}
    for target, p in [("saved", None), ("short", 0), ("long", 1)]:
        subset = [r for r in data if p is None or r[0]["prompt"] == p]
        for k, suffix in (("saved_s", ""), ("http_s", "_http")):
            out[target + suffix] = fraction(*(math.fsum(pair[j][k] for pair in subset) for j in (0, 1)))
    out["http_s"] = out.pop("saved_http")
    if noise:
        out["jitter"] = max(fraction(a["saved_s"], b["saved_s"]) for a, b in data)
    else:
        out["speedup"] = 1 / (1 - out["saved"])
        out["request_speedups"] = stats(a["saved_s"] / b["saved_s"] for a, b in data)
    return out


# Zero-based adjacent visits in A, B order, excluding the first two A visits.
PAIRS = [(2, 3), (5, 4), (7, 6), (8, 9)]


def compare(rows, group):
    check(len(rows) in (2, 10) and "".join(x["side"] for x in rows) == ORDER[: len(rows)], "block order")
    ids = set()
    hashes = {}
    sources = {}
    last = 0
    for v in rows:
        check(v["settings"] == rows[0]["settings"] and len(v["rows"]) == 9, "Settings or sample count changed")
        check(
            sources.setdefault(v["revision"], v["source"]) == v["source"],
            "Different source forms within a group",
        )
        for i, r in enumerate(v["rows"]):
            check((r["index"], r["prompt"], r["measured"]) == (i, SCHEDULE[i], i >= 3), "Request order")
            check(r["id"] not in ids and last < r["start_ns"] < r["saved_ns"], "Overlapping or duplicate rows")
            ids.add(r["id"])
            last = r["saved_ns"]
            key = (r["sha256"], r["pixels"])
            check(
                hashes.setdefault(r["prompt"], key) == key,
                f"PNG or RGB mismatch at visit {v['label']}, request {i}",
            )
    noise = contrast([rows[:2]], True)
    bound = max(noise[k] for k in ("saved", "short", "long"))

    def pooled(items):
        result = pool(items)
        result["warmup_steps_s"] = [v["server"]["warmup_s"] for v in items]
        result["rounded_warmup_s"] = [sum(v["server"]["warmup_s"]) for v in items]
        result["prime_by_prompt"] = {
            str(p): stats(
                r["saved_s"] for v in items for r in v["rows"] if not r["measured"] and r["prompt"] == p
            )
            for p in [0, 1]
        }
        return result

    accuracy = {
        str(i): dict(png=hashes[i][0], rgb=hashes[i][1], matches_reference=hashes[i] == REFERENCE[i])
        for i in (0, 1)
    }
    ok = all(row["matches_reference"] for row in accuracy.values())
    result = dict(
        group=group,
        arms=GROUPS[group],
        sources=sources,
        accuracy=accuracy,
        exact_reference=ok,
        noise=noise,
        noise_bound=bound,
        AA=pooled(rows[:2]),
        timing_screen=None,
    )
    if len(rows) == 2:
        result["eligible_screen"] = ok
        return result
    pairs = [(rows[i], rows[j]) for i, j in PAIRS]
    aggregate = contrast(pairs)
    blocks = [dict(order=n, gains=contrast(g)) for n, g in (("ABBA", pairs[:2]), ("BAAB", pairs[2:]))]
    neighbors = [dict(a=x["label"], b=y["label"], gains=contrast([(x, y)])) for x, y in pairs]
    a, b = zip(*pairs)
    metrics = [aggregate[k] for k in ("saved", "short", "long")]
    if group == "clean":
        criteria = dict(nonregression=min(metrics) >= -bound)
    else:
        criteria = dict(
            minimum=aggregate["saved"] >= 0.015,
            above_noise=aggregate["saved"] > bound,
            blocks=min(g["gains"]["saved"] for g in blocks) > bound,
            neighbors=min(g["gains"]["saved"] for g in neighbors) > 0,
            prompts=min(metrics[1:]) > 0,
        )
    result.update(
        A=pooled(a),
        B=pooled(b),
        pooled=aggregate,
        blocks=blocks,
        matched=neighbors,
        criteria=criteria,
        timing_screen=all(criteria.values()),
        eligible_screen=all(criteria.values()) and ok,
    )
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("group", choices=GROUPS)
    ap.add_argument("directory", type=Path)
    action = ap.add_mutually_exclusive_group(required=True)
    action.add_argument("--visit", type=int)
    action.add_argument("--aa", action="store_true")
    action.add_argument("--compare", action="store_true")
    ap.add_argument("--gpu", type=int)
    ap.add_argument("--port", type=int, default=34721)
    a = ap.parse_args()
    if a.group != "pre":
        check(re.fullmatch("[0-9a-f]{40}", HEAD) and HEAD not in (MAIN, PRE), "Pin the final PR commit")
    base = a.directory / a.group
    if a.visit is not None:
        check(a.gpu is not None, "Choose the idle physical GPU")
        arm(a.group, a.visit)
        if a.visit > 1:
            check((base / f"{a.visit-1:02}" / "complete.json").is_file(), "Run visits in order")
        visit(base / f"{a.visit:02}", a.group, a.visit, a.gpu, a.port)
    else:
        rows = []
        for i in range(1, 3 if a.aa else 11):
            folder = base / f"{i:02}"
            row = read_visit(folder, a.group, i)
            check(row == load(folder / "complete.json"), "Visit files changed")
            rows.append(row)
        result = compare(rows, a.group)
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0 if result["eligible_screen"] else 2


if __name__ == "__main__":
    sys.exit(main())
