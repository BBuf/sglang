"""Replay the Qwen-Image-2.1-Turbo image-edit benchmark against a fresh SGLang server."""
import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import time

import requests
from PIL import Image, ImageDraw

PROMPTS = [
    "Change the season to winter.",
    "Preserve the subjects, poses and arrangement of the landscape. Change the season to a snowy winter afternoon with cool shadows and soft light.",
]
REFERENCE_SHA = "e3ef31ce2bf5f9a6f45c13f65b4728a87cc767cbcc8f0313aa1a4c8014dae85d"


def unique_reference(image, index):
    w, h = image.size
    box = (5 * index, (7 * index) % 55, w - 3 * index, h - 2 * index)
    result = image.crop(box).resize((w, h), Image.Resampling.LANCZOS)
    if index % 2:
        alpha = result.getchannel("A")
        ImageDraw.Draw(alpha).rectangle(
            (w // 4, h // 4, w // 4 + w // 8, h // 4 + h // 8), fill=10 * index
        )
        result.putalpha(alpha)
    buf = io.BytesIO()
    result.save(buf, format="PNG", compress_level=3)
    return buf.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:32114")
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--server-output", type=Path, required=True)
    parser.add_argument("--changing-input", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    args.server_output.mkdir(parents=True, exist_ok=True)
    ref = args.reference.read_bytes()
    assert hashlib.sha256(ref).hexdigest() == REFERENCE_SHA
    with Image.open(io.BytesIO(ref)) as image:
        variants = [unique_reference(image.convert("RGBA"), i) for i in range(11)] if args.changing_input else None
    session = requests.Session()
    session.trust_env = False
    session.get(args.url + "/health", timeout=30).raise_for_status()
    rows = []
    for i, prompt_index in enumerate([0, 1, 0] + [1, 0] * 4):
        payload = dict(prompt=PROMPTS[prompt_index], size="1024x1024", seed=42,
                       num_inference_steps=8, guidance_scale=1.0, true_cfg_scale=1.0,
                       negative_prompt="", generator_device="cpu", response_format="b64_json",
                       output_format="png", output_compression=0, quality="lossless",
                       perf_dump_path=str((args.server_output / f"{i}-perf.json").resolve()))
        image_bytes = ref if variants is None else variants[i]
        start = time.monotonic()
        response = session.post(args.url + "/v1/images/edits", data=payload,
                                files={"image": ("reference.png", image_bytes, "image/png")}, timeout=600)
        response.raise_for_status()
        output, = response.json()["data"]
        png = base64.b64decode(output["b64_json"], validate=True)
        (args.out / f"{i}.png").write_bytes(png)
        elapsed = time.monotonic() - start
        with Image.open(io.BytesIO(png)) as image:
            image.load()
            assert image.size == (1024, 1024) and image.mode == "RGBA"
        rows.append(dict(index=i, measured=i >= 3, prompt=payload["prompt"], seconds=elapsed,
                         reference_sha256=hashlib.sha256(image_bytes).hexdigest(),
                         png_sha256=hashlib.sha256(png).hexdigest()))
    (args.out / "responses.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
