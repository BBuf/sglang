"""Save the real PNGs from five LongCat request variants on a running revision."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
from reproduce import generate

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('out',type=Path)
p.add_argument('--port',type=int,default=14030)
args=p.parse_args()
args.out.mkdir(exist_ok=False,parents=True)
w=json.loads(Path(__file__).with_name('workload.json').read_text())
cases={'default':{},'seed7':{'seed':7},'seed233':{'seed':233},'cfg1':{'guidance_scale':1.0},'n2':{'n':2}}
scores={}
for tag,updates in cases.items():
    for prompt,text in w['prompts'].items():
        req=dict(w['params'],**w['sglang'])
        req.update(updates,prompt=text,model=w['model_id'],response_format='b64_json',output_format='png')
        _,_,reply=generate(json.dumps(req).encode(),args.port)
        results=json.loads(reply)['data']
        assert len(results)==req['n']
        for i,v in enumerate(results):
            data=base64.b64decode(v['b64_json'],validate=True)
            name=f'{tag}-{prompt}-{i}.png'
            (args.out/name).write_bytes(data)
            scores[name]=hashlib.sha256(data).hexdigest()
(args.out/'sha256.json').write_text(json.dumps(scores,sort_keys=True,indent=2)+'\n')
