"""Time native SGLang Wan 5B image-to-video jobs against an already running local server."""
import argparse
import hashlib
import json
import statistics
import subprocess
import time
import uuid
from pathlib import Path

import requests


PROMPTS = {
    "short": "Make the two podcast hosts nod as they listen to each other. Keep the studio lighting steady.",
    "long": (
        "Animate the podcast hosts in this studio photograph. Both hosts nod slowly and look toward each other. "
        "Keep the microphones, coffee mugs, wall lettering and camera position steady."
    ),
}
REFERENCE_SHA = "e3ef31ce2bf5f9a6f45c13f65b4728a87cc767cbcc8f0313aa1a4c8014dae85d"


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def run(session, endpoint, sample, reference, output, server_output):
    output.mkdir()
    perf_dir = server_output.resolve() / "wan-benchmark-perf"
    perf_dir.mkdir(parents=True, exist_ok=True)
    server_perf = perf_dir / f"{uuid.uuid4().hex}.json"
    fields = dict(prompt=PROMPTS[sample], negative_prompt="", width=960, height=928, num_frames=81,
                  fps=24, num_inference_steps=40, guidance_scale=4.0, flow_shift=5.0, seed=1101,
                  num_outputs_per_prompt=1, generator_device="cpu", quality="lossless",
                  output_compression=64, x264_preset="ultrafast", perf_dump_path=str(server_perf))
    write_json(output/"request.json", fields)
    start=time.monotonic_ns()
    image=reference.read_bytes()
    if hashlib.sha256(image).hexdigest()!=REFERENCE_SHA:
        raise ValueError("Unexpected reference PNG content")
    response=session.post(endpoint+"/v1/videos", data=fields,
                          files={"input_reference":("reference.png",image,"image/png")}, timeout=300)
    if not response.ok:
        (output / "create-error.txt").write_text(response.text)
    response.raise_for_status()
    job=response.json()
    job_url=endpoint+"/v1/videos/"+job["id"]
    while job["status"] not in ("completed","failed","canceled","cancelled"):
        if (time.monotonic_ns()-start)/1e9>1800:
            raise TimeoutError(job["id"])
        time.sleep(.1)
        response=session.get(job_url,timeout=60)
        response.raise_for_status()
        job=response.json()
    write_json(output/"job.json", job)
    if job["status"]!="completed":
        raise RuntimeError(job)
    response=session.get(job_url+"/content",timeout=300)
    received=time.monotonic_ns()
    response.raise_for_status()
    video=output/"output.mp4"
    video.write_bytes(response.content)
    saved=time.monotonic_ns()
    (output / "perf.json").write_bytes(server_perf.read_bytes())
    stream,=json.loads(subprocess.check_output([
        "ffprobe","-v","error","-select_streams","v:0","-count_frames","-show_entries",
        "stream=codec_name,width,height,nb_read_frames,r_frame_rate","-of","json",str(video)
    ]))["streams"]
    assert (stream["codec_name"],stream["width"],stream["height"],int(stream["nb_read_frames"]),stream["r_frame_rate"])==("h264",960,928,81,"24/1")
    with (output/"framehash.txt").open("wb") as hashes:
        subprocess.run(["ffmpeg","-v","error","-i",str(video),"-map","0:v:0","-pix_fmt","rgb24",
                        "-f","framehash","-hash","sha256","-"],stdout=hashes,check=True)
    timing=dict(prompt=sample,sha256=hashlib.sha256(response.content).hexdigest(),
                elapsed_http_s=(received-start)/1e9,elapsed_saved_s=(saved-start)/1e9)
    write_json(output/"timing.json",timing)
    return timing


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint",default="http://127.0.0.1:32150")
    parser.add_argument("--reference",type=Path,required=True)
    parser.add_argument("--output-dir",type=Path,required=True)
    parser.add_argument("--server-output", type=Path, default=Path("outputs"), help="Server output directory shared by the local server and client")
    parser.add_argument("--prompts",nargs="+",choices=PROMPTS,default=["short","short","long","short","long"])
    args=parser.parse_args()
    directory=args.output_dir.resolve()
    directory.mkdir(parents=True,exist_ok=False)
    with requests.Session() as session:
        samples=[run(session,args.endpoint.rstrip("/"),name,args.reference,directory/f"{i:02}-{name}",args.server_output)
                 for i,name in enumerate(args.prompts)]
    result={"requests":samples}
    if len(samples)>1:
        result["warm_requests_dropped"]=1
        result["p50"]={name:statistics.median(row[name] for row in samples[1:])
                       for name in ("elapsed_saved_s","elapsed_http_s")}
    write_json(directory/"summary.json",result)
    print(json.dumps(result,indent=2))
