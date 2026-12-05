"""Replay SANA-Video using SGLang's native HTTP endpoint and the complete downloaded H.264."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import uuid
from urllib.parse import quote, urlsplit
from urllib.request import Request, urlopen

PROMPTS = (
    "A bicycle rolls slowly along a quiet riverside path. The camera follows it from the side. motion score: 30.",
    "A bicycle rolls slowly along a quiet riverside path in the morning. The side-mounted camera tracks the bicycle at a steady speed. The front wheel crosses a small shadow and the rider rings a bell once. A bridge is visible in the distance and light ripples move across the water. Keep the rider and bicycle in the same direction and maintain the same camera height through the full shot. motion score: 30.",
)
FIELDS = dict(seed=1234, size="832x480", num_inference_steps=50, guidance_scale=6.0,
    negative_prompt="blurry, low quality, temporal artifacts", fps=16, num_frames=81,
    num_outputs_per_prompt=1, generator_device="cpu", x264_preset="ultrafast",
    output_compression=50, quality="lossless")

def multipart(prompt, steps=50):
    token="----sglang-sana-"+uuid.uuid4().hex
    chunks=[]
    for name,value in {"prompt":prompt,**FIELDS,"num_inference_steps":steps}.items():
        chunks.append(f'--{token}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode())
    chunks.append(f'--{token}--\r\n'.encode())
    return b"".join(chunks),"multipart/form-data; boundary="+token

def fetch(url,request_id,deadline,data=None,content=None):
    remaining=deadline-time.monotonic()
    if remaining<=0:raise TimeoutError(request_id)
    headers={"X-Request-ID":request_id}
    if content:headers["Content-Type"]=content
    with urlopen(Request(url,data=data,headers=headers),timeout=remaining) as response:
        return response.read()

def visit(options,prompt_id,phase,index,steps=50):
    name=f"{options.label}-{phase}-{index}";path=options.out/(name+".mp4")
    body,kind=multipart(PROMPTS[prompt_id], steps)
    start=time.monotonic_ns();deadline=time.monotonic()+options.timeout
    job=json.loads(fetch(options.endpoint+"/v1/videos",name,deadline,body,kind))
    uri=options.endpoint+"/v1/videos/"+quote(job["id"],safe="")
    while job["status"]!="completed":
        if job["status"] in {"failed","cancelled","canceled","expired","error"}:
            raise RuntimeError(job)
        time.sleep(min(.05,max(0,deadline-time.monotonic())))
        job=json.loads(fetch(uri,name,deadline))
    content=fetch(uri+"/content",name,deadline)
    path.write_bytes(content)
    end=time.monotonic_ns()
    return {"job":job["id"],"visit":phase,"index":index,"prompt_id":prompt_id,
            "start_monotonic_ns":start,"saved_monotonic_ns":end,"e2e_ms":(end-start)/1e6,
            "service_inference_s":job.get("inference_time_s"),"peak_mib":job.get("peak_memory_mb"),
            "bytes":len(content),"sha256":hashlib.sha256(content).hexdigest(),"file":path.name}

def main():
    arg=argparse.ArgumentParser()
    arg.add_argument("--endpoint",default="http://127.0.0.1:37400")
    arg.add_argument("--out",required=True,type=Path)
    arg.add_argument("--label",required=True)
    arg.add_argument("--timeout",type=float,default=1200)
    a=arg.parse_args();a.endpoint=a.endpoint.rstrip("/")
    if Path(a.label).name!=a.label or urlsplit(a.endpoint).hostname not in {"127.0.0.1","localhost","::1"}:
        arg.error("use a simple run label and a loopback endpoint")
    a.out.mkdir(parents=True,exist_ok=False)
    with (a.out/"requests.jsonl").open("x") as f:
        for phase,count in [("warmup",2),("timing",4)]:
            for i in range(count):
                result=visit(a,i%2,phase,i)
                print(json.dumps(result),file=f,flush=True)
                print(phase,i,result["e2e_ms"],result["sha256"],flush=True)
if __name__=="__main__":main()
