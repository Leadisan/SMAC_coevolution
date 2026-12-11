"""Build action-return supervision from strictly developmental episodes, grouped by opening."""
import gzip,json,sys,hashlib
from collections import Counter
from pathlib import Path
import numpy as np
from encode import context,representation
HERE=Path(__file__).resolve().parent;H=HERE.parent;ROOT=H.parents[1]
def read(p):return json.loads(p.read_text())
def paths():
    for r in read(H/'experience/all_openings.json'):
        if r['role']=='development':yield ROOT/r['path']
    for r in read(H/'experience/development_pairs.json').values():
        for a in r['alternatives']:
            if a['difference']:yield ROOT/a['path']
    for p in sorted((H/'trials/games').glob('train*/*/*/complete.json')):
        yield p.parent/str(read(p)['attempt'])/'result.json'
def hp(u):return u[2]+u[3]
def returns(f,nextrows,won):
    g=nextrows[-1];ours=f['allies'];theirs=f['visible_enemies']
    own=sum(hp(u)-(hp(g['allies'][k]) if k in g['allies'] else 0) for k,u in ours.items())
    # Count only visible decreases across consecutive observed frames. A vanishing foe is
    # unlabelled unless it occurred at the winning terminal; use a separate reliability channel.
    dmg=0;excluded=0;dead=0
    for k,u in theirs.items():
        if k in g['visible_enemies']:dmg+=hp(u)-hp(g['visible_enemies'][k]);continue
        seq=[u]+[a['visible_enemies'][k] for a in nextrows if k in a['visible_enemies']]
        dmg+=hp(u)-hp(seq[-1])
        if won and g['done']:
            dmg+=hp(seq[-1]);dead+=1
        else:excluded+=1
    return [won,(dmg-own)/110.,own/110.,dmg/110.,(len(ours)-len(g['allies']))/2.,excluded/max(1,len(theirs))]
def main():
    table={};seen=Counter();num=0
    for p in paths():
        e=read(p)['episode'];seed=e['sc2_seed']
        if seen[seed]>=14:continue
        with gzip.open(p.with_name('trace.jsonl.gz'),'rt') as fd:rr=[json.loads(l) for l in fd]
        seen[seed]+=1;num+=1
        for i in range(1,len(rr)-1,3):
            f=rr[i]
            if not f['visible_enemies']:continue
            key=(seed,i,tuple(f['actions']),f['before'])
            end=min(i+4,len(rr)-1);y=returns(f,rr[i+1:end+1],float(e['outcome']=='win'))
            if key not in table:
                table[key]=[np.asarray(representation(f,f['actions'],context(f)),dtype='f'),np.asarray(y,dtype='f'),1]
            else:
                z=table[key];z[1]+=y;z[2]+=1
    X=[];Y=[];S=[]
    for k,(x,y,n) in table.items():X.append(x);Y.append(y/n);S.append(k[0])
    np.savez_compressed(HERE/'development.npz',X=X,Y=Y,S=S)
    (HERE/'coverage.json').write_text(json.dumps(dict(trajectories=num,unique_state_actions=len(X),openings=len(set(S)),inputs=len(X[0]))))
    print((HERE/'coverage.json').read_text())
if __name__=='__main__':main()
