from collections import Counter
from pathlib import Path
import sys,gzip,json
from flight import assignment,estimate_key,hp,released,volley
H=Path(__file__).resolve().parent.parent;ROOT=H.parents[1]
def read(p):return json.loads(p.read_text())
def paths():
    for v in read(H/'experience/all_openings.json'):
        if v['role']=='development':yield ROOT/v['path']
    for p in sorted((H/'trials/games').glob('train*/giant_cover_switch/*/complete.json')):
        yield p.parent/str(read(p)['attempt'])/'result.json'
def main():
    records=Counter();seeds=set()
    for p in paths():
        ep=read(p)['episode']
        if ep['sc2_seed'] in seeds:continue
        seeds.add(ep['sc2_seed'])
        with gzip.open(p.with_name('trace.jsonl.gz'),'rt') as f:rr=list(map(json.loads,f))
        releases=[released(a,b) for a,b in zip(rr,rr[1:])]
        for j in range(2,len(releases)-2):
            if len(releases[j])!=1 or any(releases[k] for k in (j-1,j-2,j+1,j+2)):continue
            f,g,z=rr[j:j+3];a=releases[j][0];u=f['allies'][a]
            if u[0]==73:continue
            t,mode=assignment(f,a)
            if not t or any(t not in r['visible_enemies'] for r in (g,z)):continue
            v=f['visible_enemies'][t]
            if hp(v)-hp(g['visible_enemies'][t])>2.:continue
            key=estimate_key(u[0],mode);records[key,'n']+=1
            if hp(g['visible_enemies'][t])-hp(z['visible_enemies'][t])>=.50*volley(u,v):records[key,'landed']+=1
    result={'development_openings':len(seeds),'bins':{}}
    for k,typ in records:
        n=records[k,'n'];hit=records[k,'landed']
        result['bins'][k]={'opportunities':n,'confirmed':hit,'prob':(hit+1)/(n+2)}
    (H/'reservations/weights.json').write_text(json.dumps(result,indent=1));print(result)
if __name__=='__main__':main()
