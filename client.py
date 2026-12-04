"""Send the fixed cross-endpoint sequence through one HTTP session; clock through completed PNG write."""
import argparse,base64,hashlib,io,json,os,sys,time
from pathlib import Path
import requests
from PIL import Image
p=Path(__file__).resolve().parent
def run(a):
 reg=json.loads((p/'registration.json').read_text());refs={x['file'][0]:x for x in reg['refs']};s=requests.Session();s.trust_env=False
 a.out.mkdir(parents=True,exist_ok=False);a.scratch.mkdir(parents=True,exist_ok=True);fail=0;rows=a.out/'requests.jsonl'
 seq=reg['order']
 with rows.open('x') as log:
  for i in range(a.visits):
   ix=(a.offset+i)%len(seq);route,which,image=seq[ix];pr=reg['prompts'][route+'_'+which]
   attrs=dict(prompt=pr,size='512x512',seed=1234,num_inference_steps=4,guidance_scale=1.0,n=1,generator_device='cpu',response_format='b64_json',output_format='png',output_compression=0)
   attrs['quality']='lossless'
   uid=f'{a.label}-{a.out.name}-{i:03d}';url=a.endpoint+'/v1/images/'+('generations' if route=='gen' else 'edits')
   r=dict(id=uid,order=i,cycle_index=ix,case=route,prompt=which,ref=image,phase=a.out.name,route=url.rsplit('/',1)[-1],payload=attrs,status='failed',output_files=[])
   if route=='edit':
    attrs={**attrs,'model':'black-forest-labs/FLUX.2-klein-4B','guidance_scale':'1'};attrs={k:str(v) for k,v in attrs.items()}
    attrs['quality']='lossless'
    f=p/'inputs'/(image+'.png');data=f.read_bytes();refsha=hashlib.sha256(data).hexdigest();assert refsha==refs[image]['sha256']
    req=requests.Request('POST',url,data=attrs,files={'image':(f.name,data,'image/png')},headers={'X-Request-ID':uid});r.update(payload=attrs,reference_sha=refsha)
   else:req=requests.Request('POST',url,json=attrs,headers={'X-Request-ID':uid})
   req=s.prepare_request(req);r['content_type']=req.headers['Content-Type'].split(';',1)[0];r['start_unix_ns']=time.time_ns();start=time.monotonic_ns();r['start_monotonic_ns']=start
   try:
    with s.send(req,timeout=300) as resp:
     b=resp.content;r['http']=resp.status_code
     if resp.status_code!=200:raise RuntimeError(f'HTTP {resp.status_code} '+b[:2500].decode(errors='replace'))
     j=json.loads(b);item,=j['data'];png=base64.b64decode(item['b64_json'],validate=True)
     file=a.scratch/(uid+'.png');file.write_bytes(png);end=time.monotonic_ns();r.update(saved_monotonic_ns=end,e2e_ms=(end-start)/1e6,server_id=j.get('id') or (j.get('server_metadata') or {}).get('id') or resp.headers.get('x-request-id'),server_metadata=j.get('server_metadata',{}))
     with Image.open(io.BytesIO(png)) as im:
      assert im.format=='PNG' and im.size==(512,512);rgb=im.convert('RGB');rgbsha=hashlib.sha256(rgb.tobytes()).hexdigest()
     if image:assert rgbsha!=refs[image]['pixels']
     # The timed write above uses the same tmpfs as every arm. The preserved copy and hashing are outside this boundary.
     dst=a.out/(uid+'.png');dst.write_bytes(png);file.unlink()
     r.update(status='returned',output_files=[dict(path=dst.name,sha256=hashlib.sha256(png).hexdigest(),rgb_sha256=rgbsha)])
   except Exception as exc:r.update(status='oom' if 'out of memory' in str(exc).lower() else 'failed',error=repr(exc));fail+=1
   print(json.dumps(r),file=log,flush=True)
 return int(fail>0)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--model',choices=['klein'],required=True);a.add_argument('--label',required=True);a.add_argument('--endpoint',required=True);a.add_argument('--visits',type=int,required=True);a.add_argument('--offset',type=int,default=0);a.add_argument('--out',type=Path,required=True);a.add_argument('--scratch',type=Path,required=True);sys.exit(run(a.parse_args()))
