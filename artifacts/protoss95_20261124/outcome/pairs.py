"""Prepare exact common-prefix preference pairs for the action-conditioned neural head."""
from pathlib import Path
import sys,hashlib,json
import numpy as np
from encode import representation,context
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'preference'))
import fit
def main():
    rows={};scanned=0
    for s,p,q in fit.pairs():
        if not q.with_name('trace.jsonl.gz').is_file():continue
        b,n=fit.trace(p),fit.trace(q);bo=fit.read(p)['episode'];no=fit.read(q)['episode']
        assert bo['sc2_seed']==no['sc2_seed'] and bo['scenario_sha256']==no['scenario_sha256']
        scanned+=1
        for i,(f,g) in enumerate(zip(b,n)):
            if f['actions']==g['actions']:continue
            if any(f[k]!=g[k] for k in ('allies','visible_enemies','masks','p0')):break
            key=s,i,tuple(f['actions']),tuple(g['actions']),f['before']
            if key not in rows:
                ctx=context(f);rows[key]=[representation(f,f['actions'],ctx),representation(f,g['actions'],ctx),[]]
            rows[key][2].append(int(no['outcome']=='win')-int(bo['outcome']=='win'));break
    L=[];R=[];Y=[];S=[]
    for k,(a,b,y) in rows.items():
        if a!=b:L.append(a);R.append(b);Y.append(np.mean(y));S.append(k[0])
    np.savez_compressed(HERE/'forks.npz',L=np.array(L,'f'),R=np.array(R,'f'),Y=np.array(Y,'f'),S=S)
    print('scanned',scanned,'forks',len(Y),'seeds',len(set(S)),flush=True)
if __name__=='__main__':main()
