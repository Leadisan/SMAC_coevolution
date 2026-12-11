"""Join observed first-step distances to committed native actions without opening any evaluation games."""
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent

def read(path):
    with gzip.open(path,'rt') as f:return json.load(f)

def write(path,data):
    temporary=path.with_name(path.name+'.pending')
    with gzip.open(temporary,'wt') as f:json.dump(data,f,allow_nan=False,separators=(',',':'))
    temporary.replace(path)

def scan(root):
    out=root/'distance_shards';out.mkdir(exist_ok=True); allrows={};n=0;hashes={}
    for f in sorted((root/'shards').glob('*.json.gz')):
        n+=1
        key=f.name; side=out/key
        if not side.exists():
            shard=read(f);c={};traces={}
            for w in shard['opportunities']:
                t=w['step'];aid=f"u{w['owner']}";state=w['payload']['state'];x=state['allies'][aid];speed=state['unit_type_profiles'][str(x['unit_type_id'])]['movement_speed_native'];pos=x['position']
                for a,z in w['branches'].items():
                    folder=z['evidence'];trace=HERE/folder/'trajectory.json.gz'
                    if folder not in traces:traces[folder]=read(trace)
                    row=traces[folder][t-1];assert row['owner_action']==int(a) and row['before_sha256']==w['before_sha256']
                    dist=row['route']['displacement'];command=math.dist(pos,state['movement_candidates'][aid][a]['destination']);nominal=min(command,speed*state['step_mul']/16)
                    c[f"{shard['seed']}:{t}:{a}"]=dict(physical_distance=dist,nominal_step_distance=nominal,command_distance=command,
                          displacement_fraction=dist/nominal if dist is not None else None,alive_after=row['route']['owner_alive'])
            write(side,dict(source=hashlib.sha256(f.read_bytes()).hexdigest(),samples=c))
        z=read(side);hashes[key]=z['source']; assert all(k not in allrows for k in z['samples']);allrows.update(z['samples'])
    write(root/'step_distance.json.gz',dict(schema='samples keyed by seed:step:action, before-action speed cap, realized magnitude from same bound unit next native observation; null on death',shards=hashes,samples=allrows)); print(n,len(allrows))

if __name__=='__main__':scan(HERE if len(sys.argv)==1 else HERE/sys.argv[1])
