"""Repeat the real six-request mixture on one live local SGLang server."""
from argparse import ArgumentParser
from base64 import b64decode
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter_ns
from urllib.request import Request,urlopen

def run(endpoint, sequence, destination):
    destination.mkdir(parents=True)
    with (destination / 'requests.jsonl').open('x') as log:
        for i,entry in enumerate(sequence):
            body=json.dumps(entry['payload']).encode()
            start=perf_counter_ns()
            req=Request(endpoint,data=body,headers={'Content-Type':'application/json',
                        'X-Request-Id':f'{destination.name}-{i:03d}'},method='POST')
            with urlopen(req,timeout=300) as result:
                data=json.load(result)
            items=[]
            for j,obj in enumerate(data['data']):
                content=b64decode(obj['b64_json'],validate=True)
                path=destination/f'{i:03d}-{j}.png'
                path.write_bytes(content)
                items.append((path,content))
            end=perf_counter_ns()
            items=[dict(file=path.name,sha256=sha256(content).hexdigest()) for path,content in items]
            if len(items)!=entry['payload']['n']:
                raise RuntimeError(f'Request {i} returned an unexpected number of images')
            print(json.dumps(dict(case=entry['case'],prompt=entry['prompt_name'],start_ns=start,
                                  saved_ns=end,e2e_ms=(end-start)/1e6,items=items)),file=log,flush=True)

if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--url',default='http://127.0.0.1:19711/v1/images/generations')
    p.add_argument('--warm-cycles',type=int,default=2)
    p.add_argument('--timed-cycles',type=int,default=4)
    args=p.parse_args()
    cases=json.loads(Path(__file__).with_name('cycle.json').read_text())
    run(args.url,cases*args.warm_cycles,args.out/'warm')
    run(args.url,cases*args.timed_cycles,args.out/'timed')
