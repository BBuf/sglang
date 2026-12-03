"""Generate the ten HiDream quality images or score them with SGLang's CPU metrics."""

import argparse
import base64
import json
import math
from pathlib import Path

from reproduce import check_png, generate


def image_path(folder, seed, prompt):
    return folder / f"{seed}-{prompt}.png"


def generate_images(workloads, folder, port):
    folder.mkdir(exist_ok=False, parents=True)
    for case in workloads:
        size = tuple(map(int, case["params"]["size"].split("x")))
        for key, prompt in case["prompts"].items():
            fields = {
                **case["params"],
                **case["sglang"],
                "model": case["model_id"],
                "prompt": prompt,
                "response_format": "b64_json",
                "output_format": "png",
            }
            _, _, reply = generate(json.dumps(fields).encode(), port)
            digest = check_png(reply, size)
            png = base64.b64decode(
                json.loads(reply)["data"][0]["b64_json"], validate=True
            )
            target = image_path(folder, fields["seed"], key)
            target.write_bytes(png)
            print(f"{digest}  {target}")


def score_images(workloads, main, head, clip_model):
    import numpy as np
    import torch
    from PIL import Image
    from skimage.metrics import peak_signal_noise_ratio, structural_similarity
    from transformers import AutoImageProcessor, CLIPModel

    checkpoint = str(clip_model) if clip_model else "openai/clip-vit-large-patch14"
    options = (
        {} if clip_model else {"revision": "32bd64288804d66eefd0ccbe215aa642df71cc41"}
    )
    processor = AutoImageProcessor.from_pretrained(checkpoint, **options)
    model = CLIPModel.from_pretrained(checkpoint, **options).to("cpu").eval()

    def embedding(rgb):
        inputs = processor(images=Image.fromarray(rgb), return_tensors="pt")
        with torch.no_grad():
            features = model.get_image_features(**inputs)
            if hasattr(features, "image_embeds"):
                features = features.image_embeds
            elif hasattr(features, "pooler_output"):
                features = features.pooler_output
            features = features / features.norm(dim=-1, keepdim=True)
        return features.cpu().numpy().flatten()

    rows = []
    for case in workloads:
        seed = case["params"]["seed"]
        for key in case["prompts"]:
            images = []
            for folder in (main, head):
                with Image.open(image_path(folder, seed, key)) as im:
                    if im.size != (2048, 2048) or im.mode != "RGB":
                        raise ValueError(f"unexpected image format at {seed}-{key}")
                    images.append(np.array(im))
            reference, candidate = images
            ssim = float(
                structural_similarity(
                    reference, candidate, channel_axis=2, data_range=255
                )
            )
            psnr = float(peak_signal_noise_ratio(reference, candidate, data_range=255))
            mae = float(
                np.abs(
                    candidate.astype(np.float32) - reference.astype(np.float32)
                ).mean()
            )
            features = [embedding(im) for im in images]
            clip = float(np.dot(*features))
            rows.append(
                dict(
                    seed=seed,
                    prompt=key,
                    ssim=ssim,
                    psnr_db=psnr if math.isfinite(psnr) else None,
                    mae=mae,
                    clip=clip,
                    passed=(
                        ssim >= 0.95 and psnr >= 28.0 and mae <= 8.0 and clip >= 0.92
                    ),
                )
            )
    print(json.dumps(rows, indent=2))
    return all(row["passed"] for row in rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--workloads",
        type=Path,
        default=Path(__file__).with_name("quality-workloads.json"),
    )
    sub = parser.add_subparsers(dest="action", required=True)
    gen = sub.add_parser("generate")
    gen.add_argument("output", type=Path)
    gen.add_argument("--port", type=int, default=14031)
    score = sub.add_parser("score")
    score.add_argument("main", type=Path)
    score.add_argument("head", type=Path)
    score.add_argument(
        "--clip-model", type=Path, help="local ViT-L/14 snapshot at the pinned revision"
    )
    args = parser.parse_args()
    cases = json.loads(args.workloads.read_text())
    if args.action == "generate":
        generate_images(cases, args.output, args.port)
    else:
        raise SystemExit(
            0 if score_images(cases, args.main, args.head, args.clip_model) else 1
        )
