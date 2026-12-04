"""Capture a separate two-step native trace at the timed video geometry."""
import argparse
import json
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from sana_video_client import visit


def control(endpoint, key, action, arguments):
    req = Request(endpoint + "/" + action, data=json.dumps(arguments).encode(),
                  headers={"Content-Type":"application/json", "Authorization":"Bearer " + key})
    with urlopen(req, timeout=180) as r:
        return r.read()


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--endpoint", default="http://127.0.0.1:37400")
    cli.add_argument("--key-file", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--label", required=True)
    cli.add_argument("--timeout", type=float, default=180)
    opts = cli.parse_args()
    if urlsplit(opts.endpoint).hostname not in {"localhost","127.0.0.1","::1"} or Path(opts.label).name != opts.label:
        cli.error("use an explicit loopback endpoint and a plain label")
    opts.endpoint=opts.endpoint.rstrip("/")
    opts.out=opts.out.resolve()
    opts.out.mkdir(parents=True, exist_ok=False)
    key=opts.key_file.read_text().strip()
    if not key:raise ValueError("empty profiler key")
    trace=opts.out/"trace"
    trace.mkdir()
    warm=visit(opts,0,"profile-warmup",0,steps=2)
    start=control(opts.endpoint,key,"start_profile",{"output_dir":str(trace),"activities":["CPU","GPU"],"record_shapes":True,"with_stack":False})
    (opts.out/"start.json").write_bytes(start)
    try:
        diagnostic=visit(opts,0,"profile",0,steps=2)
    finally:
        (opts.out/"stop.json").write_bytes(control(opts.endpoint,key,"stop_profile",{}))
    (opts.out/"requests.json").write_text(json.dumps([warm,diagnostic],indent=2)+"\n")
    traces=list(trace.rglob("*-rank-0.trace.json.gz"))
    if len(traces)!=1 or traces[0].stat().st_size < 65536:
        raise RuntimeError("expected one complete native rank-0 trace")
    print(traces[0])


if __name__=="__main__":
    main()
