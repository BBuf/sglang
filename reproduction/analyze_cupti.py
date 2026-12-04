"""Read each rank's native kernels in stream order, anchored on the untouched two real FP32 GEMMs."""
import argparse
import collections
import gzip
import json
from pathlib import Path
import os
import sys
from typing import NamedTuple

import ijson

class Kernel(NamedTuple):
    name: str
    ts: float
    duration: float
    graph: int | str | None
    node: int | None
    correlation: int | None

FULL_SHAPE=[1,20,112,32760]
BMM1="cutlass3x_sm100_simt_sgemm_f32_f32_f32_f32_f32_32x32x16_1x1x1_3_ntn_align1_bias_f32_relu"
BMM2="cutlass3x_sm100_simt_sgemm_f32_f32_f32_f32_f32_128x64x16_1x1x1_3_tnn_align1_bias_f32_relu"
PROJECT="nvjet_sm100_tst_128x256_64x6_2x1_2cta_v_bz_TTT"


def parse(path, graph):
    launch_count=0
    host_correlations=collections.Counter()
    rows=[]
    by_stream=collections.defaultdict(list)
    # Real full-scale traces are multiple GB decompressed. Retain only four
    # scalar fields per device kernel; event categories include large tensors.
    with gzip.open(path,'rb') as f:
        for event in ijson.items(f, 'traceEvents.item', use_float=True):
            if event.get('ph') != 'X':
                continue
            category=event.get('cat')
            if category in ('cuda_runtime','cuda_driver'):
                if 'graphlaunch' in event['name'].lower():
                    launch_count += 1
                    host_correlations[event.get('args',{}).get('correlation')] += 1
            elif category=='kernel':
                by_stream[event['pid'],event['tid']].append(Kernel(
                    sys.intern(event['name']),event['ts'],event['dur'],
                    event['args'].get('graph id'),event['args'].get('graph node id'),
                    event['args'].get('correlation')))
    for stream,values in by_stream.items():
        values.sort(key=lambda e:e.ts)
        for offset,anchor in enumerate(values):
            if anchor.name!=BMM2:continue
            prev=values[max(0,offset-5):offset]
            following=values[offset+1:offset+8]
            first=[v for v in prev if v.name==BMM1]
            output=next((i for i,v in enumerate(following) if v.name==PROJECT),None)
            if len(first)!=1 or output is None:continue
            part=following[:output]
            section=[first[0],anchor,*part,following[output]]
            graph_ids={e.graph for e in section}
            is_graph=(len(graph_ids)==1 and next(iter(graph_ids)) not in (None,0,'0',''))
            correlations={e.correlation for e in section}
            corr=next(iter(correlations)) if len(correlations)==1 else None
            linked=(is_graph and corr is not None and host_correlations[corr]==1
                    and all(e.node not in (None,0) for e in section))
            rows.append(dict(linked_device_nodes=len(section) if linked else 0,
                launch_correlation=corr if linked else None,stream=stream,names=[v.name for v in part],kernel_us=[v.duration for v in part],
                anchor_us=anchor.duration,projection_us=following[output].duration,graph_ids=sorted(map(str,graph_ids)),
                graph_tag_ok=is_graph,first_ts=section[0].ts,last_ts=section[-1].ts))
    rows.sort(key=lambda r:r['first_ts'])
    signatures=collections.Counter(tuple(r['names']) for r in rows)
    errors=[]
    if len(rows)!=80:errors.append(f'expected 80 anchored complete sections, observed {len(rows)}')
    if len(signatures)!=1:errors.append('variable matched kernel chains across the 80 layers/CFG calls')
    if graph and (not launch_count or not all(r['graph_tag_ok'] for r in rows)):errors.append('missing actual graph launch or inconsistent nonzero device graph IDs on section')
    if not graph and any(r['graph_tag_ok'] for r in rows):errors.append('unexpected graph tags on the eager anchors')
    sections_per_launch=collections.Counter(r['launch_correlation'] for r in rows if r['linked_device_nodes'])
    if graph and (launch_count!=4 or sorted(sections_per_launch.values())!=[20]*4):
        errors.append('incomplete unique host cudaGraphLaunch correlation at one or more matched layer sections')
    return dict(linked_device_nodes=sum(r['linked_device_nodes'] for r in rows),
                matched_sections_per_actual_launch=dict(sections_per_launch),path=str(path),rows=rows,stacks=[dict(names=k,count=v) for k,v in signatures.items()],launch_count=launch_count,errors=errors)


def main():
    a=argparse.ArgumentParser()
    for name in ('main_eager','clean_eager','main_graph','clean_graph'):a.add_argument('--'+name.replace('_','-'),type=Path)
    a.add_argument('--out',type=Path,required=True);args=a.parse_args()
    results={k:parse(v,k.endswith('_graph')) for k,v in vars(args).items() if k!='out' and v}
    issues=[k+': '+msg for k,r in results.items() for msg in r['errors']]
    for mode in ['eager','graph']:
        ref,head=results.get('main_'+mode),results.get('clean_'+mode)
        if ref and len(ref['stacks'])==1:
            seq=ref['stacks'][0]['names']
            if (len(seq)!=2 or 'BinaryFunctor<float, float, float' not in seq[0]
                or 'bfloat16_copy_kernel_cuda' not in seq[1]):issues.append(mode+': reference FP32 product/cast signature did not match.')
    for key in ['eager','graph']:
        ref,head=results.get('main_'+key),results.get('clean_'+key)
        if not ref or not head or len(head['stacks'])!=1:continue
        chain=head['stacks'][0]['names']
        if len(chain)!=1 or 'mul' not in chain[0].lower() or 'bfloat16_copy_kernel_cuda' in chain[0]:
            issues.append(key+': candidate did not realize exactly one multiplication device kernel with no subsequent cast.')
    if 'clean_eager' in results and 'clean_graph' in results and results['clean_eager']['stacks']!=results['clean_graph']['stacks']:
        issues.append('actual candidate complete kernel chain differed in graph and eager.')
    if 'main_eager' in results and 'main_graph' in results and results['main_eager']['stacks']!=results['main_graph']['stacks']:
        issues.append('actual main complete kernel chain differed in graph and eager.')
    out=dict(all_four_same_gpu_arms=len(results)==4,device_evidence_complete=len(results)==4 and not issues,
             issues=issues,results=results)
    args.out.write_text(json.dumps(out,indent=2)+'\n')
    print({k:(len(v['rows']),len(v['stacks']),v['launch_count']) for k,v in results.items()},issues)
    if issues:raise SystemExit(1)
if __name__=='__main__':main()
