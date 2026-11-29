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
    "Use the first image as the main subject and bring in winter light from the second image.",
    "Keep the lettering and the placement of people from the first reference. Use the colors and the soft winter light of the second reference."
]
REFERENCE_SHA = "e3ef31ce2bf5f9a6f45c13f65b4728a87cc767cbcc8f0313aa1a4c8014dae85d"
UPLOAD_SHAS = [
    "10c66c3750a635cd9c37234beb907853d1ed5aee6ad4cfd0d069455f5220d90e",
    "2732bd61c199611e2cc4f7cae1fb2723681b656547126c2eba5955d8f3fb71fd",
    "008c796ba7db7c6bad25bd36236fe3134825e5aa763098356a6f648cef1454d7",
    "16241890048e96fc8d6e927ab7bf92c772494517d038faf1cde7ea6d4e88b5c9",
    "009c11374d77eae3fb19510841ab12e17f6d678cd55ae13ceb3be59142b5c981",
    "4325902e9db6c78542f8ba752ba880488f36a55670df9268785963fa009af61d",
    "0cbb41a33853654eb72fe3a98de433d47d8ab2ac6239067e21dd8f7f585f709f",
    "24c82c8242e152b87908885cc9866df760180b583b1eb34bfebefcafd440fdb7",
    "45ef361b57d8dae3b585326dfcb4599c1666e2ff47389c46fec94ecd37e6f92c",
    "ee64ee0d50c3b7cba5d3bdd010d41198f3b6c02d689e9033a04cd5dfe94ac644",
    "e3af6b69f29e4c524cd07cea1c2760e52e5e37eac67668c88d0526d1a4626975",
    "adddcc9cd2355606cbe06ded259c8471ec3216afd948f13e10cb52ab96bab9a6",
    "32858c9ad88cc3d743b73f21f5b9f819e96e22cf766f1070dc72aa31bc7e85c6",
    "33d9e1ae0ea8f6985ec5c962fded283963cfdca807de46e48ac73588aab7cba4",
    "e8e07e07f994ff35895044938955e2c2ba6d6406c94f8628e73347b62408a7b1",
    "20fac4f36604fc624c7cdade2c692caeee3da949285638e07b93aa70d7cbc5f1",
    "014590263f3976e13fd9d6aa90899a198096983dd5e07fd017670de81d12ab98",
    "06297e024ea8c0caa56170128ae5541cd88da7f6cdd01579172cbcbc76fd2e76",
    "14435b8e9eb33f00e4927117837980f9fbc1a006cd5a3183826978f258f31c6f",
    "e86436b7a6042f2ceeff1fd5a974af02944a0c065fa3bcb302ccd0d59d9963c5",
    "cc8323b5c61feb776526e61fd129d9cdef031788ed984e6c5b47dd73cdf16894",
    "9daa5702112008903450cac0aee38cd7bc7cb036e0f444364140141ca004cf2c"
]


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
    parser.add_argument("--server-output", type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    server_output = (args.server_output or args.out / "server").resolve()
    server_output.mkdir(parents=True, exist_ok=True)
    source = args.reference.read_bytes()
    assert hashlib.sha256(source).hexdigest() == REFERENCE_SHA
    inputs = args.out / "uploads"
    inputs.mkdir(exist_ok=True)
    with Image.open(io.BytesIO(source)) as ref:
        image = ref.convert("RGBA")
    for index, expected in enumerate(UPLOAD_SHAS):
        data = unique_reference(image, index)
        assert hashlib.sha256(data).hexdigest() == expected, index
        (inputs / f"{index}.png").write_bytes(data)
    if args.prepare_only:
        return
    rows = []
    with requests.Session() as session:
        for i in range(11):
            order = [i, 11 + i] if i % 2 == 0 else [11 + i, i]
            start = time.monotonic()
            payload = dict(prompt=PROMPTS[i % 2], size="1024x1024", seed=42,
                           num_inference_steps=8, guidance_scale=1.0, true_cfg_scale=1.0,
                           negative_prompt="", generator_device="cpu", response_format="b64_json",
                           output_format="png", output_compression=0, quality="lossless",
                           perf_dump_path=str(server_output / f"{i}-perf.json"))
            uploads = []
            for index in order:
                data = (inputs / f"{index}.png").read_bytes()
                assert hashlib.sha256(data).hexdigest() == UPLOAD_SHAS[index]
                uploads.append(("image", ("reference.png", data, "image/png")))
            response = session.post(args.url + "/v1/images/edits", data=payload,
                                    files=uploads, timeout=600)
            response.raise_for_status()
            output, = response.json()["data"]
            png = base64.b64decode(output["b64_json"], validate=True)
            (args.out / f"{i}.png").write_bytes(png)
            elapsed = time.monotonic() - start
            with Image.open(io.BytesIO(png)) as image:
                image.load()
                assert image.size == (1024, 1024) and image.mode == "RGBA"
            rows.append(dict(index=i, measured=i >= 3, prompt=payload["prompt"], seconds=elapsed,
                             upload_sha256=[UPLOAD_SHAS[index] for index in order],
                             png_sha256=hashlib.sha256(png).hexdigest()))
    (args.out / "responses.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
