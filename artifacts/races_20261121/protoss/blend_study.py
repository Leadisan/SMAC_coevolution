from persistent import job,ProcessPoolExecutor
from experiment import HERE,native
from pathlib import Path
import json
spec=HERE.parent/'specialist'

def get(s,a,i):
 for root in (HERE,spec):
    home=root/'games'/s/a/f'{i:03d}';p=home/'completion.json'
    if not p.is_file():continue
    receipt=native.read(p);folder=home/str(receipt['attempt']);r=native.read(folder/'result.json')
    assert r['arm']==a and r['arm_sha']==native.sha(HERE/'arms'/f'{a}.json') and r['manifest_sha']==native.sha(native.manifest(s))
    assert receipt['sha']==native.sha(folder/'result.json') and r['trace_sha']==native.sha(folder/'trace.jsonl.gz') and r['episode']['replay_sha256']==native.sha(folder/'episode.SC2Replay')
    return r,folder

def ids(s):
 return [i for i,ep in enumerate(native.read(native.manifest(s))['episodes'],1) if 'colossus' in ep['episode_config']['team_gen']['ally_team']]
if __name__=='__main__':
 jobs=[]
 for s in ('D','V','X'):
    for i in ids(s):
        for a in ('blend','covered_blend'):
            if not get(s,a,i):jobs.append((s,a,i))
 print({s:len(ids(s)) for s in ('D','V','X')},'needed',len(jobs),flush=True)
 with ProcessPoolExecutor(4) as pool:
    for _ in pool.map(job,jobs):pass
 print('complete',len(jobs),flush=True)
