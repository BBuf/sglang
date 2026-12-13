"""Native SGLang Cosmos3 Nano Sim-Auto reproduction. See README.md."""

import argparse
import hashlib
import json
import math
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path
from statistics import median
from time import monotonic_ns as now, sleep

MODEL = "nvidia/Cosmos3-Nano-Sim-Auto"
REVISION = "c08cb0d15eeb09629bf1b8721fbb601cde38627c"
PIPELINE = "Cosmos3NanoSimAutoPipeline"
MAIN = "66b325374820e6c51d29c2c3287b9f0705c5e92e"
CONTROL = "6c63d0294fa329e2bb0e75d6cbd8e9069cfe55573cbaffb3f407e9d03a2d4cd2"
WEIGHTS = "13ee63a69caf205b9f03897c492f0cccd0fe29a7f533e57d14548b34fb9afada"
PROMPTS = (
    "A car travels along a tree-lined suburban street.",
    "A dashboard camera looks straight ahead as the car follows a suburban road through a quiet "
    "neighborhood. Tall trees shade the pavement, hedges line each side and low brick houses "
    "stand behind their gardens. Afternoon sunlight moves across the empty road. The camera "
    "remains fixed to the car as the view advances smoothly.",
)
ORDER = "AAAABBAABBA"
QUALITY = {"reference": "main-eager", "q-main": "main", "q-head": "head", "q-eager": "head-eager"}
BASELINES = {"final": "main", "bcg": "head-eager"}
WARM, STEADY = 12, 24


def require(valid, reason):
    if not valid:
        raise ValueError(reason)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save(path, data):
    with path.open("x") as f:
        json.dump(data, f, allow_nan=False)


def verify_model(root):
    # Rebuild a fingerprint of the 34 runtime files for REVISION.
    rows = []
    for file in sorted(root.rglob("*"), key=lambda p: p.relative_to(root).as_posix()):
        name = file.relative_to(root).as_posix()
        if name.startswith(".") or file.suffix not in (".json", ".safetensors", ".txt", ".jinja"):
            continue
        size = file.stat().st_size
        large = name.endswith(".safetensors") or name == "text_tokenizer/tokenizer.json"
        h = hashlib.sha256() if large else hashlib.sha1(f"blob {size}\0".encode())
        with file.open("rb") as f:
            for buf in iter(lambda: f.read(8 << 20), b""):
                h.update(buf)
        rows.append(f"{name} {size} {h.hexdigest()}\n")
    require(len(rows) == 34 and digest("".join(rows).encode()) == WEIGHTS, "weight revision")


def visits(group):
    if group == "quality":
        return QUALITY
    return {f"{group}-{i:02d}-{k}": BASELINES[group] if k == "A" else "head" for i, k in enumerate(ORDER)}


def samples(slot):
    n = (3 if slot == "reference" else 6) if slot in QUALITY else WARM + STEADY
    for i in range(n):
        kind = "long" if i % 2 else "short"
        yield f"{i:02d}-{kind}", kind, slot in QUALITY or i == 0


def payload(control, name, kind, dump, outputs):
    prompt = PROMPTS[int(kind == "long")]
    view = dict(camera_key="camera_front_wide_120fov", prompt=prompt, control_path=control)
    data = dict(
        prompt=prompt,
        seed=1101,
        guidance_scale=1.0,
        num_inference_steps=4,
        width=832,
        height=480,
        num_frames=49,
        fps=30,
        num_outputs_per_prompt=1,
        quality="lossless",
        generator_device="cpu",
        output_compression=64,
        x264_preset="ultrafast",
        multiview=dict(views=[view], resolution="480"),
        wsm={},
    )
    if dump:
        data["perf_dump_path"] = str(outputs / f"requests-{name}.json")
    return data


def command(cfg, role, outputs, python):
    data = payload(cfg["control"], "", "short", False, outputs)
    warm = {
        k: data[k]
        for k in (
            "quality",
            "guidance_scale",
            "num_outputs_per_prompt",
            "generator_device",
            "seed",
            "prompt",
            "fps",
            "num_frames",
            "multiview",
            "wsm",
            "num_inference_steps",
        )
    }
    warm["resolution"] = "480"
    port = cfg["port"]
    # fmt: off
    return ["taskset", "-c", cfg["cpus"], python, "-m", "sglang.cli.main", "serve",
            "--model-path", cfg["model"], "--model-id", MODEL, "--pipeline-class-name", PIPELINE,
            "--backend", "sglang", "--num-gpus", "1", "--tp-size", "1", "--ulysses-degree", "1",
            "--component-residency", "all=resident", "--enable-torch-compile", "false",
            "--enable-breakable-cuda-graph", str(not role.endswith("-eager")).lower(),
            "--warmup-mode", "server", "--host", "127.0.0.1", "--port", str(port),
            "--scheduler-port", str(port+200), "--master-port", str(port+400),
            "--output-path", str(outputs), "--warmup-resolutions", "832x480",
            "--warmup-num-frames", "49", "--warmup-steps", "4",
            "--warmup-sampling-params", json.dumps(warm, separators=(",", ":"))]
    # fmt: on


def inspect_log(log, model, role):
    # The two known warnings include the local path. Normalize that field only.
    advisory = "0365b1962de96bf8ce1d2701333ec3c1eb95b41a92f0a5ab7133d89aeb062fbb"
    unsupported = "0cfac06f54cea08a5fcec6744ecd1f5eafcb3e8d8bea28ddf3389697dd29d6ca"
    require("Cosmos3 multiview attention using the FlashAttention-4 CuTe backend." in log, "attention route")
    require(
        not re.search(
            r"Traceback \(most recent call last\)|CUDA out of memory|"
            r"not enough memory for the first-chunk|no single-segment first-chunk|"
            r"torch profiler started",
            log,
            re.I,
        ),
        "server error or profiler",
    )
    messages = []
    for line in log.splitlines():
        if "[diffusion bcg]" in line.lower():
            suffix = re.sub(r"\x1b\[[0-9;]*m", "", line[line.lower().index("[diffusion bcg]") :])
            fp = digest(suffix.replace(model, "<MODEL>").encode())
            if (
                suffix.startswith("[Diffusion BCG] captured 1 segment(s), 11 tensor input(s) for signature ")
                and "(1, 390, 4096)" in suffix
                and not re.search(r"miss|failed|eager|fallback|reject", suffix, re.I)
            ):
                fp = "capture"
            messages.append(fp)
    expected = {"main": [advisory, unsupported], "head": [advisory, "capture"]}
    require(messages == expected.get(role, []), "unexpected graph log or capture count")


def serve(cfg, slot, role, work, run):
    args = command(cfg, role, work / "outputs", sys.executable)
    if not run:
        print("OMP_NUM_THREADS=8", shlex.join(args))
        return
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == cfg["device"], "device changed")
    require(
        os.getenv("SGLANG_DISABLE_COSMOS3_GUARDRAILS", "0") == "0"
        and os.getenv("SGLANG_ENABLE_FUSED_QKNORM_ROPE", "1") == "1"
        and not any(
            os.getenv(k)
            for k in (
                "SGLANG_GIT_COMMIT",
                "SGLANG_ADMIN_API_KEY",
                "SGLANG_PROFILE_WITH_STACK",
                "CUDA_LAUNCH_BLOCKING",
                "SGLANG_DIFFUSION_SYNC_STAGE_PROFILING",
                "CUDA_INJECTION64_PATH",
            )
        )
        and not any(k.startswith("SGLANG_DIFFUSION_BCG_") for k in os.environ),
        "use a clean serving environment",
    )
    if slot not in QUALITY:
        require(read(work.parent / "quality.json")["config"] == cfg, "check quality first")
    verify_model(Path(cfg["model"]))
    (work / "outputs").mkdir(parents=True)
    save(work / "launch.json", dict(command=args, config=cfg, started=now()))
    os.environ["OMP_NUM_THREADS"] = "8"
    with (work / "server.log").open("xb") as f:
        os.dup2(f.fileno(), 1)
        os.dup2(f.fileno(), 2)
    os.execvp(args[0], args)


def get(session, url, timeout):
    response = session.get(url, timeout=timeout, allow_redirects=False)
    require(response.status_code == 200 and not response.history, "GET failed")
    return response.json()


def take(session, url, data, folder):
    start = now()
    response = session.post(url, json=data, allow_redirects=False, timeout=180)
    require(response.status_code in (200, 201, 202) and not response.history, "POST failed")
    job = response.json()
    rid = job["id"]
    require(re.fullmatch("[A-Za-z0-9_-]{8,100}", rid), "invalid video ID")
    states = [[now(), job]]
    while job["status"] != "completed":
        require(
            job["status"] not in ("failed", "canceled", "cancelled") and now() - start < 180 * 10**9,
            "failed or expired video",
        )
        sleep(0.005)
        job = get(session, url + "/" + rid, 30)
        require(job["id"] == rid, "ID changed")
        states.append([now(), job])
    response = session.get(url + "/" + rid + "/content", allow_redirects=False, timeout=120)
    body = response.content
    received = now()
    require(response.status_code == 200 and not response.history and body, "empty video")
    with (folder / "output.mp4").open("xb") as f:
        f.write(body)
    saved = now()
    return dict(start_ns=start, received_ns=received, saved_ns=saved, states=states)


def check_card(card):
    (model,) = card["data"]
    require(
        (
            model["id"],
            model["pipeline_class"],
            model["num_gpus"],
            model["dit_precision"],
            model["vae_precision"],
        )
        == (MODEL, PIPELINE, 1, "bf16", "bf16"),
        "model, precision or placement",
    )


def check_stage(path, rid, expected):
    report = read(path)
    require(
        report["request_id"] == rid
        and report["commit_hash"] == expected
        and any(s["name"] == "Cosmos3SimAutoRolloutStage" and s["duration_ms"] > 0 for s in report["steps"]),
        "wrong server code or stage",
    )


def client(cfg, slot, role, work, send):
    rows = [
        (work / "requests" / name, payload(cfg["control"], name, kind, dump, work / "outputs"))
        for name, kind, dump in samples(slot)
    ]
    if not send:
        print(json.dumps([x[1] for x in rows], indent=2))
        return
    import requests

    base = f"http://127.0.0.1:{cfg['port']}/v1"
    with requests.Session() as session:
        session.trust_env = False
        card = get(session, base + "/models", 10)
        check_card(card)
        log = (work / "server.log").read_bytes()
        inspect_log(log.decode(errors="replace"), cfg["model"], role)
        save(work / "ready.json", dict(card=card, size=len(log), sha256=digest(log)))
        for folder, data in rows:
            folder.mkdir(parents=True)
            save(folder / "request.json", data)
        pending = []
        try:
            for folder, data in rows:
                pending.append((folder, take(session, base + "/videos", data, folder)))
        finally:
            for folder, record in pending:
                video = (folder / "output.mp4").read_bytes()
                save(folder / "receipt.json", dict(record, sha256=digest(video), size=len(video)))
    require(len(pending) == len(rows), "incomplete visit")
    expected = MAIN if role.startswith("main") else cfg["head"]
    for (_, data), (_, record) in zip(rows, pending, strict=True):
        if "perf_dump_path" in data:
            check_stage(Path(data["perf_dump_path"]), record["states"][-1][1]["id"], expected)
    log = (work / "server.log").read_bytes()
    inspect_log(log.decode(errors="replace"), cfg["model"], role)
    save(work / "done.json", dict(size=len(log), sha256=digest(log), stopped=now()))
    print(f"Received and saved {len(rows)} videos. Stop this server before the next visit.")


def frames(path):
    source = ["-protocol_whitelist", "file", "-f", "mov", "-i", str(path)]
    probe = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                *source,
                "-show_entries",
                "stream=codec_name,width,height,pix_fmt,avg_frame_rate,time_base:frame=pts",
                "-of",
                "json",
            ]
        )
    )
    (stream,) = probe["streams"]
    require(
        (stream["codec_name"], stream["width"], stream["height"], stream["pix_fmt"], stream["avg_frame_rate"])
        == ("h264", 832, 480, "yuv420p", "30/1"),
        "unexpected video format",
    )
    num, den = map(int, stream["time_base"].split("/"))
    require(
        [row["pts"] * num * 30 for row in probe["frames"]] == [i * den for i in range(49)],
        "frame count or PTS",
    )
    lines = subprocess.check_output(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-xerror",
            *source,
            "-map",
            "0:v:0",
            "-fps_mode",
            "passthrough",
            "-f",
            "framehash",
            "-hash",
            "sha256",
            "-",
        ],
        text=True,
    )
    hashes = [row.rsplit(",", 1)[1].strip() for row in lines.splitlines() if not row.startswith("#")]
    require(len(hashes) == 49 and all(re.fullmatch("[a-f0-9]{64}", h) for h in hashes), "incomplete decode")
    return hashes


def check_video(info, folder, outputs, previous, stop, seen):
    states = info["states"]
    ticks = [info["start_ns"], *[t for t, _ in states], info["received_ns"], info["saved_ns"]]
    require(
        previous < ticks[0] < ticks[-1] < stop
        and all(type(t) is int for t in ticks)
        and all(x < y for x, y in zip(ticks, ticks[1:])),
        "clock order",
    )
    job = states[-1][1]
    rid = job["id"]
    require(
        re.fullmatch("[A-Za-z0-9_-]{8,100}", rid)
        and rid not in seen
        and all(s["id"] == rid for _, s in states)
        and states[0][1]["status"] == "queued"
        and all(s["status"] not in ("completed", "failed", "cancelled", "canceled") for _, s in states[:-1])
        and job["status"] == "completed"
        and job["progress"] == 100
        and not job.get("error")
        and job["size"] == "832x480"
        and job["num_outputs"] == 1
        and not job.get("url")
        and job["file_paths"] == [job["file_path"]] == [str(outputs / (rid + ".mp4"))],
        "job identity or completion",
    )
    seen.add(rid)
    path = folder / "output.mp4"
    native = folder.parent.parent / "outputs" / (rid + ".mp4")
    video = path.read_bytes()
    require(
        len(video) == info["size"] and digest(video) == info["sha256"] and video == native.read_bytes(),
        "native output mismatch",
    )
    return rid, frames(path)


def verify(cfg, slot, role, work, state):
    launch = read(work / "launch.json")
    ready = read(work / "ready.json")
    done = read(work / "done.json")
    log = (work / "server.log").read_bytes()
    outputs = work / "outputs"
    check_card(ready["card"])
    require(
        launch["config"] == cfg and launch["command"] == command(cfg, role, outputs, cfg["python"]),
        "launch mismatch",
    )
    require(
        state["previous"] < launch["started"] < done["stopped"]
        and 0 < ready["size"] <= done["size"] <= len(log),
        "visit order or log",
    )
    for stage in (ready, done):
        prefix = log[: stage["size"]]
        require(digest(prefix) == stage["sha256"], "log changed")
        inspect_log(prefix.decode(errors="replace"), cfg["model"], role)
    previous = launch["started"]
    rows = []
    dumps = set()
    for name, kind, dump in samples(slot):
        folder = work / "requests" / name
        data = payload(cfg["control"], name, kind, dump, outputs)
        require(read(folder / "request.json") == data, "payload drift")
        r = read(folder / "receipt.json")
        rid, hashes = check_video(r, folder, outputs, previous, done["stopped"], state["ids"])
        require(hashes == state["frames"].setdefault(kind, hashes), "decoded frame mismatch")
        if dump:
            path = Path(data["perf_dump_path"])
            dumps.add(path)
            check_stage(path, rid, MAIN if role.startswith("main") else cfg["head"])
        previous = r["saved_ns"]
        rows.append(
            dict(
                kind=kind,
                start_ns=r["start_ns"],
                saved_ns=previous,
                http_ms=(r["received_ns"] - r["start_ns"]) / 1e6,
                saved_ms=(previous - r["start_ns"]) / 1e6,
            )
        )
    require(
        set(outputs.glob("requests-*.json")) == dumps
        and {p.name for p in (work / "requests").iterdir()} == {n for n, _, _ in samples(slot)},
        "unexpected dumps or requests",
    )
    state["previous"] = done["stopped"]
    return rows


def quality(cfg, root, state):
    for slot, role in QUALITY.items():
        verify(cfg, slot, role, root / slot, state)
    require(state["frames"]["short"] != state["frames"]["long"], "same output for both prompts")
    return dict(config=cfg, frames=state["frames"])


def percentile(values, p):
    seq = sorted(values)
    require(seq and all(0 < t < 900000 for t in seq), "invalid samples")
    pos = (len(seq) - 1) * p
    return seq[int(pos)] + (pos - int(pos)) * (seq[math.ceil(pos)] - seq[int(pos)])


def metrics(rows):
    require(len(rows) == STEADY, "need 24 steady requests")
    duration = (rows[-1]["saved_ns"] - rows[0]["start_ns"]) / 1e9
    stats = {field: distribution([r[field + "_ms"] for r in rows]) for field in ("http", "saved")}
    return dict(**stats, window_s=duration, requests_s=STEADY / duration, frames_s=49 * STEADY / duration)


def distribution(values):
    return dict(n=len(values), p50_ms=percentile(values, 0.50), p95_ms=percentile(values, 0.95))


def score(group, windows):
    require(list(windows) == list(visits(group)), "expected AAA, ABBA, ABBA")
    rows = list(windows.values())
    rates = [metrics(w) for w in rows]
    result = {}
    for field in ("http", "saved"):
        times = [m[field]["p50_ms"] for m in rates]
        noise = 100 * (max(times[:3]) - min(times[:3])) / median(times[:3])
        pairs = []
        for i in (3, 7):
            a, b = median([times[i], times[i + 3]]), median(times[i + 1 : i + 3])
            delta = 100 * (a - b) / a
            pairs.append(
                dict(
                    a_ms=a,
                    b_ms=b,
                    reduction_pct=delta,
                    speedup=a / b,
                    passed=delta > noise and (group != "bcg" or delta >= 1.5),
                )
            )
        summary = {}
        for side, slots in (("A", (3, 6, 7, 10)), ("B", (4, 5, 8, 9))):
            pooled = {}
            for kind in ("all", "short", "long"):
                values = [
                    r[field + "_ms"] for s in slots for r in rows[s] if kind == "all" or r["kind"] == kind
                ]
                require(len(values) == (96 if kind == "all" else 48), "unbalanced samples")
                pooled[kind] = distribution(values)
            summary[side] = dict(
                arm=BASELINES[group] if side == "A" else "head",
                median_p50_ms=median(times[s] for s in slots),
                median_p95_ms=median(rates[s][field]["p95_ms"] for s in slots),
                median_requests_s=median(rates[s]["requests_s"] for s in slots),
                median_frames_s=median(rates[s]["frames_s"] for s in slots),
                groups=pooled,
            )
        result[field] = dict(
            aa_spread_pct=noise,
            p50_by_visit_ms=times,
            pairs=pairs,
            summary=summary,
            passed=all(p["passed"] for p in pairs),
        )
    return dict(metrics=result, passed=all(v["passed"] for v in result.values()))


def control(path):
    data = frames(path)
    frame_digest = digest(("\n".join(data) + "\n").encode())
    require(
        frame_digest == "aeccf6160fed5187f8093f9e9ffef878acd9f6d709c859ac89d2eccd046a9988",
        "control frames differ",
    )
    require(digest(path.read_bytes()) == CONTROL, "control frames match but MP4 bytes differ")
    return dict(mp4_sha256=CONTROL, frame_list_sha256=frame_digest, frames=len(data))


def main():
    os.umask(0o077)
    groups = ["quality", *BASELINES]
    schedule = {slot: role for g in groups for slot, role in visits(g).items()}
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("plan")
    sub.add_parser("control").add_argument("file", type=Path)
    for name in ("init", "serve", "client", "quality", "score"):
        p = sub.add_parser(name)
        p.add_argument("root", type=Path)
        if name == "init":
            p.add_argument("--model", type=Path, required=True, help=f"{MODEL} at {REVISION}")
            p.add_argument("--control", type=Path, required=True)
            p.add_argument("--head", required=True, help="Full PR commit")
            p.add_argument("--port", type=int, required=True)
        elif name in ("serve", "client"):
            p.add_argument("slot", choices=schedule)
            p.add_argument("--run" if name == "serve" else "--send", action="store_true")
        elif name == "score":
            p.add_argument("group", choices=BASELINES)
    args = parser.parse_args()
    action = args.action
    if action == "plan":
        for slot, role in schedule.items():
            print(
                slot,
                role.split("-")[0],
                "BCG flag",
                not role.endswith("-eager"),
                "HTTP requests",
                len(list(samples(slot))),
            )
        return
    if action == "control":
        print(json.dumps(control(args.file.resolve(strict=True))))
        return
    root = args.root.resolve()
    if action == "init":
        require(
            1024 <= args.port <= 65135 and args.head != MAIN and re.fullmatch("[a-f0-9]{40}", args.head),
            "port or PR SHA",
        )
        device = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        require(
            re.fullmatch("GPU-[a-fA-F0-9]{8}(-[a-fA-F0-9]{4}){3}-[a-fA-F0-9]{12}", device),
            "set one physical GPU UUID",
        )
        cpus = sorted(os.sched_getaffinity(0))
        require(len(cpus) >= 8, "allow at least eight CPUs")
        require(args.model.is_dir(), "missing local snapshot")
        control(args.control.resolve(strict=True))
        root.mkdir()
        save(
            root / "setup.json",
            dict(
                model=str(args.model.resolve()),
                control=str(args.control.resolve()),
                device=device,
                python=sys.executable,
                script=digest(Path(__file__).read_bytes()),
                cpus=",".join(map(str, cpus)),
                port=args.port,
                head=args.head,
            ),
        )
        return
    cfg = read(root / "setup.json")
    require(cfg["script"] == digest(Path(__file__).read_bytes()), "script changed")
    require(digest(Path(cfg["control"]).read_bytes()) == CONTROL, "control changed")
    if action in ("serve", "client"):
        if getattr(args, "run", False) or getattr(args, "send", False):
            require(cfg["python"] == sys.executable, "interpreter changed")
            require(cfg["cpus"] == ",".join(map(str, sorted(os.sched_getaffinity(0)))), "CPU mask changed")
        slot = args.slot
        role = schedule[slot]
        if action == "serve":
            if args.run:
                group = "quality" if slot in QUALITY else slot.split("-")[0]
                order = list(visits(group))
                for earlier in order[: order.index(slot)]:
                    require((root / earlier / "done.json").is_file(), "finish previous slots first")
            serve(cfg, slot, role, root / slot, args.run)
        else:
            client(cfg, slot, role, root / slot, args.send)
        return
    state = dict(previous=0, ids=set(), frames={})
    reference = quality(cfg, root, state)
    if action == "quality":
        save(root / "quality.json", reference)
        print("Quality checked against both eager reference videos.")
        return
    require(read(root / "quality.json") == reference, "quality reference changed")
    windows = {
        slot: verify(cfg, slot, role, root / slot, state)[WARM:] for slot, role in visits(args.group).items()
    }
    stats = score(args.group, windows)
    print(json.dumps(dict(group=args.group, main=MAIN, head=cfg["head"], **stats), indent=2))
    if not stats["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
