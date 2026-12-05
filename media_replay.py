"""Replay the recorded two warmups and four 50-step requests against one SGLang server."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import time
from urllib.request import Request, urlopen
p=argparse.ArgumentParser();p.add_argument('--port',type=int,default=30000);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
payloads=json.loads(Path(__file__).with_name('request-payloads.json').read_text())
a.output.mkdir(parents=True,exist_ok=False)
with (a.output/'requests.jsonl').open('w') as table:
    for i,key in enumerate(['image_short','image_long']*3):
        body=json.dumps(payloads[key]).encode()
        start=time.monotonic_ns()
        request=Request(f'http://127.0.0.1:{a.port}/v1/images/generations',body,{'Content-Type':'application/json','X-Request-Id':f'moss50-{i}-{key}'})
        with urlopen(request,timeout=600) as response:
            data=json.load(response)
        image=base64.b64decode(data['data'][0]['b64_json'],validate=True);path=a.output/f'{i:02d}-{key}.png';path.write_bytes(image);finish=time.monotonic_ns()
        table.write(json.dumps(dict(index=i,phase='warmup' if i<2 else 'timing',prompt=key,e2e_ms=(finish-start)/1e6,bytes=len(image),sha256=hashlib.sha256(image).hexdigest()))+'\n')
