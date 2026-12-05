"""Run one Kandinsky VSR job against a real native service and archive the response."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import urllib.error
import urllib.request


def store(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def read(url, payload=None):
    req = urllib.request.Request(url, data=json.dumps(payload).encode() if payload is not None else None,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as response:
        return response.read()


def fixtures(path, frames):
    path.mkdir(parents=True, exist_ok=True)
    for name, source, hz in (("a","testsrc2",440), ("b","smptebars",660)):
        output = path / f"{name}-{frames}.mp4"
        subprocess.run(["ffmpeg", "-nostdin", "-n", "-loglevel", "error",
            "-f", "lavfi", "-i", f"{source}=size=384x256:rate=24",
            "-f", "lavfi", "-i", f"sine=frequency={hz}:sample_rate=44100",
            "-t", str(frames / 24), "-frames:v", str(frames), "-c:v", "libx264",
            "-crf", "18", "-threads", "1", "-pix_fmt", "yuv420p", "-c:a", "aac", str(output)], check=True)
        facts = subprocess.check_output(["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(output)])
        parsed = json.loads(facts)
        assert any(s.get("nb_frames") == str(frames) and s.get("codec_type") == "video" for s in parsed["streams"])
        assert any(s.get("codec_type") == "audio" for s in parsed["streams"])
        store(path / f"{name}-{frames}.json", {"file":output.name, "sha256":hashlib.sha256(output.read_bytes()).hexdigest(),
                                              "probe":parsed})


def dispatch(args):
    output = args.out
    output.mkdir(parents=True, exist_ok=False)
    endpoint = args.endpoint.rstrip("/") + "/v1/videos"
    payload = {"video_path":str(args.video.resolve()), "sr_resolution_scale":2, "sr_tiles_batch_size":1,
               "sr_tile_min_overlap":0.2,"num_inference_steps":args.steps,"seed":42}
    if os.getenv("K6_STAGE_JSON"):
        payload["perf_dump_path"] = str(Path(os.environ["RUN_DIR"]) / "media" / f"stages-{output.name}.json")
    payload["quality"] = "lossless"
    payload["prompt"] = args.prompt
    # This endpoint expects a path on the serving host. Identical control inputs are reused.
    store(output/"request.json", payload)
    row = {"status":"failed","endpoint":endpoint,"input_sha256":hashlib.sha256(args.video.read_bytes()).hexdigest()}
    poll = float(os.getenv("K6_POLL_SECONDS","0.05"))
    row["poll_ms"] = poll * 1000
    row['timed_wall_start_ns']=time.time_ns()
    start = time.monotonic_ns()
    try:
        job = json.loads(read(endpoint, payload))
        store(output/"post.json", job)
        job_id = job["id"]
        job_url = endpoint+"/"+job_id
        row.update(id=job_id, post_ms=(time.monotonic_ns()-start)/1e6)
        while time.monotonic_ns()-start < args.timeout*1e9:
            job = json.loads(read(job_url))
            if job["status"] == "completed":
                break
            if job["status"] in {"failed","cancelled","deleted"}:
                raise RuntimeError(str(job))
            time.sleep(poll)
        else:
            raise TimeoutError("job exceeded timeout")
        content = read(job_url+"/content")
        scratch = os.getenv("K6_HTTP_SCRATCH")
        saved = (Path(scratch)/f"sr-{os.getpid()}.mp4") if scratch else (output/"generated.mp4")
        saved.write_bytes(content)
        row['timed_wall_complete_ns']=time.time_ns()
        row.update(saved_ms=(time.monotonic_ns()-start)/1e6, sha256=hashlib.sha256(content).hexdigest(),
                   bytes=len(content), status="returned")
        if saved != output/"generated.mp4":
            (output/"generated.mp4").write_bytes(content)
            saved.unlink()
        if "perf_dump_path" in payload:
            stage_result = json.loads(Path(payload["perf_dump_path"]).read_text())
            store(output/"stages.json", stage_result)
        probe = subprocess.check_output(["ffprobe","-v","error","-show_streams","-of","json",str(output/"generated.mp4")])
        store(output/"probe.json",json.loads(probe))
        store(output/"finished.json",job)
    except Exception as exc:
        row.update(error_type=type(exc).__name__,error=str(exc),status="failed")
        if isinstance(exc,urllib.error.HTTPError):
            row["body"] = exc.read(16384).decode(errors="replace")
        raise
    finally:
        store(output/"result.json",row)


parser = argparse.ArgumentParser(description=__doc__)
subjects = parser.add_subparsers(dest="mode", required=True)
f = subjects.add_parser("fixtures")
f.add_argument("path", type=Path)
f.add_argument("--frames", type=int, choices=[9,33,121], default=9)
r = subjects.add_parser("request")
r.add_argument("--endpoint", required=True)
r.add_argument("--video", type=Path, required=True)
r.add_argument("--steps", type=int, choices=[2,4],required=True)
r.add_argument("--out", type=Path, required=True)
r.add_argument("--prompt", required=True)
r.add_argument("--timeout", type=int, default=900)
if __name__ == "__main__":
    args = parser.parse_args()
    if args.mode == "fixtures":
        fixtures(args.path, args.frames)
    else:
        dispatch(args)
