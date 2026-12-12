"""One local SenseNova generation visit. Use the checked-out server's Python environment.

Set MODEL to a local sensenova/SenseNova-U1.5-8B-MoT snapshot at revision
9feeeab8a2792514d109cd34589342a2cc1d4ab2. Use one visible GPU and a free port.
Run from the SGLang repository root or set REPO to it. Use a fresh output directory
per launch. PORT defaults to 30000. CACHE controls the shared local caches.

    python paired.py eager main-1
    python paired.py bcg2 head-1
    python paired.py pool main-1 main-2 main-3 main-4

Use the main checkout for eager and the candidate checkout for bcg2. Restart for
each visit. Run two eager noise visits separately, then ABBA and BAAB with A=eager
and B=bcg2. Pool each measured arm separately. Requires requests and Pillow.
Each launch sends four short/long pairs. Exclude the first pair. Times are in
seconds. HTTP stops at response receipt. Saved latency includes JSON parsing,
base64 decoding and writing the PNG. Pair latency starts at the first send and
ends at the last response or write. Throughput uses the total of per-launch
steady spans including gaps between pairs. Merge logs do not prove graph replay.
"""
import argparse
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import requests
from PIL import Image

PROMPTS = [
    "A red ceramic teapot on a blue linen tablecloth.",
    "A photograph of an old brass telescope beside a wide open wooden window, a notebook with pencil sketches "
    "of the moon, a few folded star maps and a cup of tea on a weathered oak desk. Early morning mist lies "
    "between pine trees on the far hillside. Light passes through a thin curtain and reflects off the polished "
    "brass. Natural colors, fine grain, a quiet mood and a carefully balanced composition.",
]
HOST = "127.0.0.1"


def command(mode, model, port, executable):
    graph = mode == "bcg2"
    args = [
        executable, "serve", "--model-type", "diffusion", "--model-path", model,
        "--model-id", "sensenova/SenseNova-U1.5-8B-MoT", "--pipeline-class-name", "SenseNovaU1Pipeline",
        "--backend", "sglang", "--num-gpus", "1", "--component-residency", "all=resident",
        "--tp-size", "1", "--ulysses-degree", "1", "--ring-degree", "1", "--enable-cfg-parallel", "false",
        "--warmup-mode", "server" if graph else "off", "--enable-torch-compile", "false",
        "--enable-breakable-cuda-graph", str(graph).lower(), "--output-path", "",
        "--batching-mode", "dynamic", "--batching-max-size", "2", "--batching-delay-ms", "25",
        "--enable-batching-metrics",
    ]
    if graph:
        warm = dict(num_inference_steps=50, quality="lossless", prompt=PROMPTS[0],
                    guidance_scale=4.0, seed=1729, num_outputs_per_prompt=1)
        args += ["--warmup-resolutions", "512x512", "--warmup-steps", "3",
                 "--warmup-sampling-params", json.dumps(warm),
                 "--bcg-extra-warmup-sampling-params", json.dumps(dict(warm, prompt=PROMPTS))]
    return args + ["--host", HOST, "--port", str(port)]


def payload(p):
    return dict(prompt=PROMPTS[p], size="512x512", seed=1729, num_inference_steps=50,
                guidance_scale=4.0, generator_device="cuda", response_format="b64_json",
                output_format="png", output_compression=0, n=1, quality="lossless",
                allow_dynamic_batching=True)


def stats(values):
    ordered = sorted(values)
    def quantile(q):
        i = (len(ordered) - 1) * q
        j = int(i)
        return ordered[j] + (ordered[min(j+1, len(ordered)-1)] - ordered[j]) * (i-j)
    return dict(n=len(values), sum=sum(values), mean=sum(values)/len(values),
                p50=quantile(.5), p95=quantile(.95), values=values)


def summarize(visits):
    # One untimed pair, then three pairs. Include client work between pairs in the span.
    if not visits or any(len(v) != 8 for v in visits):
        raise ValueError("Expected four complete pairs per visit")
    rows = [v[i] for v in visits for i in range(2, 8)]
    spans = [(max(r["written"] for r in v[2:]) - min(r["sent"] for r in v[2:]))/1e9 for v in visits]
    result = dict(span_s=sum(spans), requests_per_s=len(rows)/sum(spans))
    for name, stop in [("http_s","received"), ("saved_s","written")]:
        result[name] = stats([(r[stop]-r["sent"])/1e9 for r in rows])
        result["pair_"+name] = stats([(max(a[stop],b[stop])-min(a["sent"],b["sent"]))/1e9
                                      for a,b in zip(rows[::2],rows[1::2])])
    return result


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n")


def native(path):
    text = (path/"server.log").read_text(errors="replace")
    if "Using explicitly specified pipeline: SenseNovaU1Pipeline" not in text:
        raise RuntimeError("Check the server pipeline")
    return text


def sample(url, path, index, gate):
    idx, lane = f"{index:03d}", index % 2
    data = payload(lane)
    save(path/f"{idx}-request.json", data)
    with requests.Session() as client:
        client.trust_env = False
        gate.wait(timeout=20)
        start = time.time_ns()
        sent = time.monotonic_ns()
        reply = client.post(url+"/v1/images/generations", json=data, timeout=(10,1200))
        received = time.monotonic_ns()
        http_s = (received-sent)/1e9
        response_ns = time.time_ns()
    reply.raise_for_status()
    obj = reply.json()
    [item] = obj["data"]
    raw = base64.b64decode(item.pop("b64_json"), validate=True)
    file = path/"out"/f"{idx}-0.png"
    file.write_bytes(raw)
    written = time.monotonic_ns()
    saved_s = (written-sent)/1e9
    native(path)
    blob = file.read_bytes()
    with Image.open(io.BytesIO(blob)) as image:
        if image.format != "PNG" or image.size != (512,512):
            raise ValueError("Invalid PNG")
        image.load()
        output = dict(file=file.name, bytes=len(blob), sha256=hashlib.sha256(blob).hexdigest(),
                      mode=image.mode, pixels=hashlib.sha256(image.tobytes()).hexdigest())
    row = dict(index=index, prompt=lane, start_ns=start, response_ns=response_ns, pair=index//2,
               seed=1729, sent=sent, received=received, written=written, http_s=http_s, saved_s=saved_s,
               headers={k:v for k,v in reply.headers.items() if k.lower() not in ("set-cookie","authorization")},
               response=obj, outputs=[output])
    save(path/f"{idx}-result.json", row)
    print(index, lane, round(saved_s,4), output["sha256"][:16], flush=True)
    return row


def measure(url, path, mode):
    rows, pairs = [], []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for j in range(4):
            gate = Barrier(2)
            jobs = [pool.submit(sample, url, path, 2*j+p, gate) for p in (0,1)]
            group = [job.result() for job in jobs]
            rows.extend(group)
            sent = [r["sent"] for r in group]
            ends = [r["received"] for r in group]
            pairs.append(dict(pair=j, start_ns=min(r["start_ns"] for r in group),
                              response_ns=max(r["response_ns"] for r in group),
                              launch_gap_ms=(max(sent)-min(sent))/1e6, overlap_ms=(min(ends)-max(sent))/1e6,
                              pair_http_s=(max(ends)-min(sent))/1e9,
                              pair_saved_s=(max(r["written"] for r in group)-min(sent))/1e9,
                              prompt_ids=[0,1], files=[r["outputs"][0]["file"] for r in group],
                              lanes=[dict(prompt=p,seed=1729) for p in (0,1)], measured=j>0, profiled=False))
            save(path/"pairs.json",pairs)
            if pairs[-1]["overlap_ms"] <= 0:
                raise RuntimeError("No HTTP overlap")
    log = native(path)
    if log.count("Processed dynamic batch of 2/2 request") != 4:
        raise RuntimeError("Expected four merged pairs")
    if mode=="bcg2" and re.search(r"\[Diffusion BCG\].*(capture failed|signature MISSED|disabled|running eager)|retrying warmup at",log,re.I):
        raise RuntimeError("Check graph capture and fallback logs")
    if any(not r["response"].get("id") for r in rows) or len({r["response"]["id"] for r in rows}) != 8:
        raise ValueError("Repeated request ID")
    pixels = [r["outputs"][0]["pixels"] for r in rows]
    if pixels != pixels[:2]*4 or pixels[0] == pixels[1]:
        raise ValueError("Unstable pixels or identical lanes")
    return rows


def environment(repo):
    env = {k:v for k,v in os.environ.items() if not k.startswith(("SGLANG_", "PYTHONPATH"))
           and "PROFILER" not in k}
    gpu = env.get("CUDA_VISIBLE_DEVICES","0")
    if not gpu or "," in gpu:
        raise ValueError("Expose one idle GPU")
    cache = Path(env.get("CACHE", Path.home()/".cache"/"paired-image")).resolve()
    (cache/"tmp").mkdir(parents=True,exist_ok=True)
    env.update(PATH=str(Path(sys.prefix)/"bin")+":"+env["PATH"], VIRTUAL_ENV=sys.prefix,
               PYTHONPATH=str(repo/"python"), HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
               CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=gpu, OMP_NUM_THREADS="4",
               HF_HOME=str(cache/"hf"), TOKENIZERS_PARALLELISM="false", PYTHONUNBUFFERED="1",
               TRITON_CACHE_DIR=str(cache/"triton"), TORCHINDUCTOR_CACHE_DIR=str(cache/"inductor"),
               TORCH_EXTENSIONS_DIR=str(cache/"ext"), TMPDIR=str(cache/"tmp"),
               SGLANG_DIFFUSION_SYNC_STAGE_PROFILING="0")
    return env


def visit(mode, path):
    repo = Path(os.environ.get("REPO",".")).resolve()
    port = int(os.environ.get("PORT","30000"))
    model = str(Path(os.environ["MODEL"]).resolve(strict=True))
    cmd = command(mode,model,port,str(Path(sys.prefix)/"bin"/"sglang"))
    env = environment(repo)
    url = f"http://{HOST}:{port}"
    path.mkdir(parents=True,exist_ok=False)
    (path/"out").mkdir()
    with requests.Session() as client, (path/"server.log").open("x") as log:
        client.trust_env = False
        start = time.monotonic()
        proc = subprocess.Popen(cmd,env=env,cwd=repo,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            startup = {}
            for route, key, timeout in [("/liveness","live_s",900),("/health","ready_s",1200)]:
                while time.monotonic() < start+timeout:
                    if proc.poll() is not None:
                        raise RuntimeError("Server exited")
                    try:
                        if client.get(url+route,timeout=3).ok:
                            startup[key] = time.monotonic()-start
                            break
                    except requests.RequestException:
                        pass
                    time.sleep(.25)
                else:
                    raise TimeoutError(route)
            save(path/"startup.json",startup)
            native(path)
            rows = measure(url,path,mode)
        finally:
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid,signal.SIGTERM)
                    proc.wait(25)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid,signal.SIGKILL)
                    proc.wait(10)
                except ProcessLookupError:
                    pass
    result = dict(mode=mode, **summarize([rows]))
    save(path/"summary.json",result)
    return result


def pool_runs(paths):
    if len(set(p.resolve() for p in paths)) != len(paths):
        raise ValueError("Duplicate visit")
    visits, modes, hashes = [], set(), set()
    for path in paths:
        record = json.loads((path/"summary.json").read_text())
        rows = [json.loads((path/f"{i:03d}-result.json").read_text()) for i in range(8)]
        modes.add(record.pop("mode"))
        hashes.add(tuple(r["outputs"][0]["pixels"] for r in rows))
        if record != summarize([rows]):
            raise ValueError("Visit summary mismatch")
        visits.append(rows)
    if len(modes)!=1 or len(hashes)!=1:
        raise ValueError("Mixed modes or outputs")
    return dict(mode=modes.pop(),**summarize(visits))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode",choices=("eager","bcg2","pool"))
    parser.add_argument("paths",nargs="+",type=Path)
    args = parser.parse_args()
    if args.mode!="pool" and len(args.paths)!=1:
        parser.error("Pass one new directory per launch")
    report = pool_runs(args.paths) if args.mode=="pool" else visit(args.mode,args.paths[0])
    print(json.dumps(report,indent=2))

