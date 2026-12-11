from pathlib import Path
from functools import lru_cache
import json,gzip,sys
import numpy as np
from inputs import extra
HERE=Path(__file__).resolve().parent;H=HERE.parent;T=H/'trials'
def load(p):return json.loads(p.read_text())
@lru_cache(12)
def frames(panel,arm,i):
    h=T/'games'/panel/arm/f'{i:03}';m=load(h/'complete.json')
    with gzip.open(h/str(m['attempt'])/'trace.jsonl.gz','rt') as fd:return list(map(json.loads,fd))
def first(n):return n['skill'] if 'skill' in n else first(n['children'][0])
def main():
    games=[r for p in sorted((T/'prefix_data').glob('*.json')) if p.name.startswith('train') for r in load(p)]
    keys=sorted(games[0]['tree']['features'][1]);nodes=[];leaves=[];flat=[];target=[];ids=[];listpan=[]
    for game_num,r in enumerate(games):
        panel=r['panel'];i=r['i'];ids.append(r['seed']);listpan.append(panel)
        def walk(n,steps):
            if 'outcome' in n:
                leaves.append((game_num,n['outcome'],steps));return n['outcome']
            node=len(nodes);nodes.append(None)
            j=n['step']-1;children=n['children'];f=frames(panel,first(children[0]),i)[j];fx=[]
            for k in range(1,len(children)):
                g=frames(panel,first(children[k]),i)[j]
                assert all(f[key]==g[key] for key in ('allies','visible_enemies','before','masks'))
                orig=n['features'][k]
                fx.append([orig[key] for key in keys]+extra(f['allies'],f['visible_enemies'],f['actions'],g['actions']))
            nodes[node]=(game_num,fx)
            labels=[walk(c,steps+[(node,k)]) for k,c in enumerate(children)]
            for k in range(1,len(children)):
                flat.append((node,k));target.append(labels[k]-labels[0])
            return labels[0]
        walk(r['tree'],[])
    dim=len(nodes[0][1][0]);maxk=max(len(r[1])+1 for r in nodes);depth=max(len(l[2]) for l in leaves)
    x=np.zeros((len(nodes),maxk,dim),'f');valid=np.zeros((len(nodes),maxk),bool);owners=[]
    for k,(g,fs) in enumerate(nodes):owners.append(g);valid[k,:len(fs)+1]=True;x[k,1:len(fs)+1]=fs
    paths=np.zeros((len(leaves),depth,2),int);mask=np.zeros((len(leaves),depth),'f')
    for j,(_,_,p) in enumerate(leaves):
        if p:paths[j,:len(p)]=p;mask[j,:len(p)]=1
    np.savez_compressed(HERE/'prefixes.npz',x=x,valid=valid,owners=owners,paths=paths,mask=mask,leaf_owner=[r[0] for r in leaves],win=[r[1] for r in leaves],flat=flat,target=target,seeds=ids,panels=listpan)
    (HERE/'feature_order.json').write_text(json.dumps(keys));print(len(games),len(nodes),len(leaves),dim,maxk,depth,flush=True)
if __name__=='__main__':main()
