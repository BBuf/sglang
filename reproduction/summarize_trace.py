"""Count first-block savings in uninstrumented real SANA CUDA traces using full FP32 BMM shapes."""
import argparse
import collections
import gzip
import json
import statistics
import re
from pathlib import Path

BMM_KEYS=[[[20,112,32760],[20,32760,112]], [[20,112,112],[20,112,32760]]]
NAMES=["cutlass3x_sm100_simt_sgemm_f32_f32_f32_f32_f32_32x32x16_1x1x1_3_ntn_align1_bias_f32_relu",
       "cutlass3x_sm100_simt_sgemm_f32_f32_f32_f32_f32_128x64x16_1x1x1_3_tnn_align1_bias_f32_relu"]


def trace_events(path):
    """Incrementally decode the top-level Chrome traceEvents array from gzip."""
    decoder = json.JSONDecoder()
    marker = re.compile(r'"traceEvents"\s*:\s*\[')
    with gzip.open(path, 'rt') as stream:
        buffer = ''
        while not (found := marker.search(buffer)):
            chunk = stream.read(1 << 18)
            if not chunk:
                raise ValueError(f'{path}: missing traceEvents array')
            buffer += chunk
        index = found.end()
        while True:
            while index < len(buffer) and buffer[index] in ' \t\r\n,':
                index += 1
            if index < len(buffer) and buffer[index] == ']':
                return
            try:
                event, index = decoder.raw_decode(buffer, index)
            except json.JSONDecodeError:
                chunk = stream.read(1 << 18)
                if not chunk:
                    raise ValueError(f'{path}: incomplete traceEvents object')
                buffer = buffer[index:] + chunk
                index = 0
                continue
            yield event
            if index > (1 << 20):
                buffer = buffer[index:]
                index = 0

def read(path,expected):
    kernel=collections.defaultdict(list)
    count=collections.Counter()
    cpu=[]
    for e in trace_events(path):
        if e.get('ph')!='X':continue
        data=e.get('args',{})
        if e.get('cat')=='kernel' and 'External id' in data:
            ext=data['External id'];count[ext]+=1
            if e['name'] in NAMES:kernel[ext].append(e)
        if e.get('cat')=='cpu_op' and e['name']=='aten::bmm' and data.get('Input Dims') in BMM_KEYS and data.get('Input type')==['float','float']:cpu.append(e)
    rows=[]
    for e in sorted(cpu,key=lambda v:v['ts']):
        a=e['args'];kind=BMM_KEYS.index(a['Input Dims']);nodes=kernel[a['External id']]
        assert count[a['External id']]==len(nodes)==1 and nodes[0]['name']==NAMES[kind] and nodes[0]['args'].get('graph id') in (None,0,'0'),(kind,nodes)
        rows.append(dict(op=kind,shape=a['Input Dims'],strides=a['Input Strides'],symbol=nodes[0]['name'],cuda_us=nodes[0]['dur'],cuda_ts=nodes[0]['ts'],cpu_ts=e['ts']))
    matched={k:[r for r in rows if r['op']==k] for k in [0,1]}
    if not all(len(v)==expected for v in matched.values()):raise ValueError(f'{path} expected {expected} per FP32 product, saw '+str({k:len(v) for k,v in matched.items()}))
    return dict(path=str(path),expected_each=expected,rows=rows,product_count={k:len(v) for k,v in matched.items()},
                sums_ms={k:sum(r['cuda_us'] for r in v)/1000 for k,v in matched.items()},median_us={k:statistics.median(r['cuda_us'] for r in v) for k,v in matched.items()})

def main():
    p=argparse.ArgumentParser()
    for s in ['main','pre','clean']:p.add_argument('--'+s,type=Path)
    p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    r={k:read(v,80 if k=='main' else 78) for k,v in vars(a).items() if k!='out' and v}
    a.out.write_text(json.dumps(r,indent=2)+'\n');print({k:x['product_count'] for k,x in r.items()})
if __name__=='__main__':main()
