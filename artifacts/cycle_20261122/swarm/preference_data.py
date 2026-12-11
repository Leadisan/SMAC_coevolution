"""Compare alternative joint decisions at identical native development history prefixes."""
from collections import defaultdict
import gzip,hashlib,json,random
from world_features import frame,encode,HERE,np
OLD=HERE.parents[1]/'races_20261121/zerg/games'
CURRENT=HERE.parent/'zerg'

def extract(only_fresh=False):
    files=defaultdict(list)
    for root,splits in [(OLD,('dev','refine','devB','devC','devD')),(HERE/'games',('D','V')),(CURRENT/'games',('train','refine','blinddev'))]:
        for s in splits:
            for path in sorted((root/s).glob('*/*/result.json')):
                result=json.loads(path.read_bytes())
                files[result['seed']].append((path,result))
    X=[];Z=[];Y=[];W=[];S=[];C=[];rng=random.Random(37)
    def emit(cur,prev,act1,act2,y,w,seed,source):
        actions=np.array([act1,act2])
        features=encode(np.stack([cur,cur]),np.stack([prev,prev]),actions).astype(np.float16)
        X.append(features[0]);Z.append(features[1]);Y.append(y);W.append(w);S.append(seed);C.append(source)
    for seed,group in sorted(files.items()):
        if len(group)<2:continue
        prefixes=defaultdict(dict)
        for path,result in group:
            with gzip.open(path.parent/'trace.gz','rt') as src:rows=json.load(src)
            hist=hashlib.sha256(str(seed).encode());prev=None
            for t,allies,foes,act,*_ in rows:
                cur=frame(allies,foes)
                if prev is None:prev=cur
                if foes:
                    key=hist.digest(),cur.tobytes(),prev.tobytes()
                    pool=prefixes[key].setdefault(tuple(act),[set(),[]])
                    # Multiple library aliases with identical continuations count once.
                    fingerprint=tuple(tuple(row[3]) for row in rows[t:t+10])
                    if fingerprint not in pool[0]:
                        pool[0].add(fingerprint);pool[1].append(result['outcome']=='win')
                hist.update(bytes(act));prev=cur
        for (_,aa,bb),table in prefixes.items():
            if len(table)<2:continue
            options=list(table);rng.shuffle(options)
            cur=np.frombuffer(aa,dtype=np.float32).reshape(10,6);prev=np.frombuffer(bb,dtype=np.float32).reshape(10,6)
            pairs=[(a,b) for i,a in enumerate(options) for b in options[i+1:]]
            rng.shuffle(pairs)
            for a,b in pairs[:12]:
                va=table[a][1];vb=table[b][1];delta=sum(va)/len(va)-sum(vb)/len(vb)
                emit(cur,prev,a,b,delta,.5+.5*min(4,min(len(va),len(vb))),seed,0)
    for p in sorted((CURRENT/'branches/train').glob('*/*.json')):
        d=json.loads(p.read_bytes())
        if d.get('acquired') not in (('fresh_native',) if only_fresh else ('fresh_native','verified_quickload')):continue
        ref=d['reference'];r=ref['brief'][0];cur=frame(r[1],r[2])
        for o in d['options']:
            v=o['v']
            if 'censored' in (v['out'],ref['out']):continue
            delta=int(v['out']=='win')-int(ref['out']=='win')
            emit(cur,cur,o['a'],d['original'],delta,3.,d['seed'],1)
    np.savez_compressed(HERE/('fresh_preference_samples.npz' if only_fresh else 'preference_samples.npz'),x=X,z=Z,y=Y,w=W,s=S,c=C)
    print('samples',len(Y),'starts',len(set(S)),'exact',sum(C),'terminal split',sum(abs(y)>.01 for y in Y),flush=True)
if __name__=='__main__':
    import sys
    extract('--fresh-only' in sys.argv)
