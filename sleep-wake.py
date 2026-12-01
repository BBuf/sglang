import base64,hashlib,json,os,sys
from pathlib import Path
import requests
root=Path(__file__).parent
url=sys.argv[1]
session=requests.Session()
session.trust_env=False
expected=(root/'A1/client/1.png').read_bytes()
request=json.loads((root/'requests.json').read_text())[1]
evidence={}
def generate():
    response=session.post(url+'/v1/images/generations',json=request,timeout=300)
    response.raise_for_status()
    png=base64.b64decode(response.json()['data'][0]['b64_json'],validate=True)
    assert png==expected
    return hashlib.sha256(png).hexdigest()
evidence['before_sleep_png_sha256']=generate()
for operation,sleeping in [('release_memory_occupation',True),('resume_memory_occupation',False)]:
    reply=session.post(url+'/'+operation,headers={'Authorization':'Bearer '+os.environ['SGLANG_ADMIN_API_KEY']},timeout=180)
    reply.raise_for_status()
    state=reply.json()
    assert state['success'] and state['sleeping']==sleeping,state
    evidence[operation]=state
evidence['after_wake_png_sha256']=generate()
(root/'C/sleep-wake.json').write_text(json.dumps(evidence,indent=2))
print('Sleep and wake returned the baseline PNG',flush=True)
