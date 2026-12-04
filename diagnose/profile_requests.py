"""Send eight warm requests and then profile one real call to each endpoint separately."""
import argparse,json,os,subprocess,sys
from pathlib import Path
from urllib.request import Request,urlopen
p=argparse.ArgumentParser();p.add_argument('reproduce',type=Path);p.add_argument('dest',type=Path);p.add_argument('--port',type=int,default=19938);a=p.parse_args()
a.dest.mkdir(parents=True,exist_ok=True)
url='http://127.0.0.1:'+str(a.port);head={'Authorization':'Bearer '+os.environ['PROFILE_KEY'],'Content-Type':'application/json'}
def control(action,body):
 with urlopen(Request(url+'/'+action,data=json.dumps(body).encode(),headers=head),timeout=180) as r:assert r.status==200
def client(label,n,offset):
 subprocess.run([sys.executable,a.reproduce/'client.py','--model','klein','--label','mixed-diagnostic','--endpoint',url,'--out',str(a.dest/label),'--scratch',str(a.dest/'save'),'--visits',str(n),'--offset',str(offset)],check=True)
client('qualification',8,0)
for i,route in enumerate(('gen','edit')):
 sub=a.dest/('trace-'+route);sub.mkdir();control('start_profile',dict(output_dir=str(sub.resolve()),activities=['CPU','GPU'],record_shapes=True,with_stack=False))
 try:client('profile-'+route,1,i)
 finally:control('stop_profile',{})
