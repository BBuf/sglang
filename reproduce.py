"""Measure a local SGLang Hy-Nomas video server and save the delivered MP4s and stage timings."""

import argparse
import hashlib
import json
import statistics
import subprocess
import time
from pathlib import Path

import requests

def get_json(response):
    response.raise_for_status()
    return response.json()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:32114")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--server-output", type=Path, required=True)
    parser.add_argument("--frames", choices=(49, 89), type=int, default=49)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    args.server_output.mkdir(parents=True, exist_ok=True)
    with requests.Session() as session:
        session.trust_env = False
        session.get(args.url + "/health", timeout=5).raise_for_status()
        rows = []
        prompts = json.loads(Path(__file__).with_name(f"requests-{args.frames}.json").read_bytes())
        for i, prompt_index in enumerate([0, 1, 0] + [1, 0] * 4):
            perf_file = (args.server_output / f"{i}-perf.json").resolve()
            payload = dict(prompts[prompt_index], perf_dump_path=str(perf_file))
            start_wall = time.time_ns()
            start = time.perf_counter()
            (args.out / f"{i}-request.json").write_text(json.dumps(payload, indent=2))
            job = get_json(
                session.post(
                    args.url + "/v1/videos",
                    files={k: (None, str(v)) for k, v in payload.items()},
                    timeout=60,
                )
            )
            endpoint = args.url + "/v1/videos/" + job["id"]
            while job["status"] not in ("completed", "failed", "cancelled", "canceled"):
                if time.perf_counter() - start > 600:
                    raise TimeoutError(job["id"])
                time.sleep(0.005)
                job = get_json(session.get(endpoint, timeout=10))
            if job["status"] != "completed":
                raise RuntimeError(job)
            response = session.get(endpoint + "/content", timeout=60)
            response.raise_for_status()
            mp4 = args.out / f"{i}.mp4"
            mp4.write_bytes(response.content)
            end_wall = time.time_ns()
            seconds = time.perf_counter() - start
            streams = json.loads(
                subprocess.check_output(
                    ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(mp4)]
                )
            )["streams"]
            assert len(streams) == 1
            assert (
                streams[0]["width"],
                streams[0]["height"],
                int(streams[0]["nb_frames"]),
            ) == (1280, 704, args.frames)
            perf = json.loads(perf_file.read_bytes())
            rows.append(
                dict(
                    i=i,
                    wall_start_ns=start_wall,
                    wall_end_ns=end_wall,
                    seconds=seconds,
                    denoise_ms=next(
                        s["duration_ms"]
                        for s in perf["steps"]
                        if s["name"] == "NomasDenoisingStage"
                    ),
                    vae_stages_ms={
                        s["name"]: s["duration_ms"]
                        for s in perf["steps"] if "decod" in s["name"].lower()
                    },
                    peak=perf["memory_checkpoints"]["runtime_peak"],
                    mp4_sha256=hashlib.sha256(response.content).hexdigest(),
                )
            )
        measured = rows[3:]
        result = dict(
            rows=rows,
            mean_e2e_s=statistics.mean(r["seconds"] for r in measured),
            p50_s=statistics.median(r["seconds"] for r in measured),
            requests_per_s=8e9
            / (measured[-1]["wall_end_ns"] - measured[0]["wall_start_ns"]),
        )
        (args.out / "results.json").write_text(json.dumps(result, indent=2) + "\n")
        print(f"8 measured requests, mean {result['mean_e2e_s']:.4f} s")


if __name__ == "__main__":
    main()
