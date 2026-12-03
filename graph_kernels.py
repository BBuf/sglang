"""Join CUDA graph API calls to the kernels actually executed on replay."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

def inspect(trace):
    events=trace["traceEvents"]
    calls=[e for e in events if e.get("cat")=="cuda_runtime" and e.get("name")=="cudaGraphLaunch"]
    gpu=[e for e in events if e.get("cat")=="kernel"]
    by_correlation={}
    for e in gpu:
        by_correlation.setdefault(e["args"]["correlation"],[]).append(e)
    out=[]
    for c in calls:
        correlation=c["args"]["correlation"]
        kernels=by_correlation.get(correlation,[])
        graph_ids={k["args"].get("graph id") for k in kernels}
        nodes={k["args"].get("graph node id") for k in kernels}
        if len(graph_ids)!=1 or None in graph_ids or None in nodes or 0 in graph_ids:
            raise ValueError(f"Cannot resolve graph nodes at correlation {correlation}")
        names=Counter(k["name"] for k in kernels)
        out.append(dict(correlation=correlation,graph_id=next(iter(graph_ids)),launched=len(kernels),
                        distinct_nodes=len(nodes),bitexact_rotary=names["_rope_rotate_half_kernel"],
                        dense_attention=sum(n for k,n in names.items() if "fmha_cutlassF_bf16" in k),
                        fused_add_rmsnorm=sum(n for k,n in names.items() if "fused_add_rmsnorm" in k.lower()),
                        collective=sum(n for k,n in names.items() if "nccl" in k.lower())))
    return out

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace",type=Path)
    args=p.parse_args()
    read=gzip.open if args.trace.suffix==".gz" else open
    with read(args.trace,"rt") as f:
        print(json.dumps(inspect(json.load(f)),indent=2))
