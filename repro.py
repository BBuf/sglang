"""Run with python repro.py server eager|bcg or python repro.py client OUT_DIR."""
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time
import requests
from PIL import Image

short = "A red ceramic teapot on a blue linen tablecloth."
long = ("A photograph of an old brass telescope beside a wide open wooden window, "
        "a notebook with pencil sketches of the moon, a few folded star maps and a cup of tea on a weathered oak desk. "
        "Early morning mist lies between pine trees on the far hillside. Light passes through a thin curtain and reflects "
        "off the polished brass. Natural colors, fine grain, a quiet mood and a carefully balanced composition.")
_, action, value = sys.argv
if action == "server":
    assert value in ("eager", "bcg")
    bcg = value == "bcg"
    os.environ.update(NCCL_P2P_DISABLE="1", NCCL_DEBUG="INFO", SGLANG_DIFFUSION_IPC_A2A="0",
        SGLANG_DIFFUSION_IPC_A2A_MULTI="0", SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS="0",
        SGLANG_DIFFUSION_TP_PEER_PARTIALS="0", SGLANG_DIFFUSION_SYNC_STAGE_PROFILING="0",
        OMP_NUM_THREADS="4", TOKENIZERS_PARALLELISM="false", CUDA_DEVICE_ORDER="PCI_BUS_ID")
    args = ["sglang", "serve", "--model-type", "diffusion", "--model-path", os.environ["MODEL"],
        "--model-id", "Qwen/Qwen-Image-2.1-Turbo", "--pipeline-class-name", "QwenImage21Pipeline",
        "--backend", "sglang", "--num-gpus", "2", "--component-residency", "all=resident",
        "--tp-size", "1", "--ulysses-degree", "2", "--ring-degree", "1", "--enable-cfg-parallel", "false",
        "--warmup-mode", "server" if bcg else "off", "--enable-torch-compile", "false",
        "--enable-breakable-cuda-graph", str(bcg).lower(), "--output-path", ""]
    if bcg:
        warm = dict(num_inference_steps=8, quality="lossless", prompt=short,
                    guidance_scale=1.0, negative_prompt="", num_outputs_per_prompt=1)
        args += ["--warmup-resolutions", "1024x1024", "--warmup-steps", "3",
                 "--warmup-sampling-params", json.dumps(warm),
                 "--bcg-extra-warmup-sampling-params", json.dumps(dict(warm, prompt=long.replace("brass", "silver")))]
    os.execvp("sglang", args + ["--host", "127.0.0.1", "--port", "34721"])
assert action == "client"
out = Path(value)
out.mkdir()
http = requests.Session()
http.trust_env = False
url = "http://127.0.0.1:34721"
for endpoint in ["/liveness", "/health"]:
    deadline = time.monotonic() + 1200
    while time.monotonic() < deadline:
        try:
            if http.get(url + endpoint, timeout=3).ok:
                break
        except requests.RequestException:
            pass
        time.sleep(0.25)
    else:
        raise TimeoutError(endpoint)
rows = []
for i, p in enumerate([short, long, short] + [short, long] * 3):
    payload = dict(prompt=p, size="1024x1024", seed=1729, num_inference_steps=8,
                   guidance_scale=1.0, negative_prompt="", generator_device="cpu",
                   response_format="b64_json", output_format="png", output_compression=0, n=1, quality="lossless")
    (out / f"{i:03}-request.json").write_text(json.dumps(payload, indent=2))
    wall = time.time_ns()
    start = time.monotonic()
    r = http.post(url + "/v1/images/generations", json=payload, timeout=1200)
    received = time.monotonic()
    r.raise_for_status()
    file = out / f"{i:03}.png"
    response = r.json()
    assert len(response["data"]) == 1
    file.write_bytes(base64.b64decode(response["data"][0].pop("b64_json"), validate=True))
    saved = time.monotonic()
    data = file.read_bytes()
    with Image.open(io.BytesIO(data)) as im:
        assert im.format == "PNG" and im.size == (1024, 1024)
        pixel_hash = hashlib.sha256(im.tobytes()).hexdigest()
    row = dict(index=i, prime=i < 3, start_ns=wall, http_s=received-start, saved_s=saved-start,
               sha256=hashlib.sha256(data).hexdigest(), pixels=pixel_hash, response=response)
    (out / f"{i:03}-result.json").write_text(json.dumps(row, indent=2))
    print(i, i >= 3, row["http_s"], row["saved_s"], row["sha256"], flush=True)
    rows.append(row)
steady = rows[3:]
span = (steady[-1]["start_ns"] - steady[0]["start_ns"]) * 1e-9 + steady[-1]["saved_s"]
print("mean saved ms", sum(x["saved_s"] for x in steady) * 1000 / len(steady))
print("images/s", len(steady) / span)
