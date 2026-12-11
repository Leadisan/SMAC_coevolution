from blend_study import get,ids
from assess import HERE,game
from experiment import native
from handoff_features import accept
from collections import Counter
from math import comb
import random,gzip,json,sys

def calc(s):
    model=native.read(HERE/'cover_model.json');choices={}
    if s in model['rows']:
        choices={r['scene']:bool(r['features'] and accept(model['selection']['rule'],r['features'])) for r in model['rows'][s]}
    pairs=[]
    for i in ids(s):
        u=get(s,'blend',i);v=get(s,'covered_blend',i)
        if not (u and v):continue
        left,l=u;right,r=v;b=left['episode'];c=right['episode'];assert b['initial_state_sha256']==c['initial_state_sha256'] and b['sc2_seed']==c['sc2_seed']
        oldb=game(s,'four_unit',i);oldc=game(s,'learned_cover' if s=='X' else 'tether' if choices[i] else 'four_unit',i)
        if oldb and oldc:assert oldb['initial_state_sha256']==b['initial_state_sha256']==oldc['initial_state_sha256']
        start=None
        with gzip.open(l/'trace.jsonl.gz','rt') as lf,gzip.open(r/'trace.jsonl.gz','rt') as rf:
            for xx,yy in zip(lf,rf):
                x=json.loads(xx);y=json.loads(yy);assert x['before']==y['before'] and x['masks']==y['masks'] and x['allies']==y['allies'] and x['visible_enemies']==y['visible_enemies']
                if x['actions']!=y['actions']:
                    start=x['step'];break
        if start is None:assert b['outcome']==c['outcome'] and b['steps']==c['steps']
        pairs.append(dict(scene=i,seed=b['sc2_seed'],modern=[b['outcome'],c['outcome']],incumbent=[oldb['outcome'],oldc['outcome']] if oldb and oldc else None,first_changed=start,blend_path=str(l.relative_to(HERE.parent)),covered_path=str(r.relative_to(HERE.parent))))
    win=lambda s:int(s=='win');z={'eligible':len(ids(s)),'done':len(pairs),'cases':pairs,'actual_blend_change':sum(r['first_changed'] is not None for r in pairs)}
    for key in ['modern','incumbent']:
        p=[r[key] for r in pairs if r[key] is not None];d=[win(a[1])-win(a[0]) for a in p];g=d.count(1);l=d.count(-1)
        z[key]=dict(n=len(p),control_wins=sum(win(a[0]) for a in p),guard_wins=sum(win(a[1]) for a in p),guard_draws=sum(a[1]=='draw' for a in p),gains=g,losses=l,exact_p=min(1,2*sum(comb(g+l,j) for j in range(min(g,l)+1))/(2**(g+l))))
    di=[(win(r['modern'][1])-win(r['modern'][0]))-(win(r['incumbent'][1])-win(r['incumbent'][0])) for r in pairs if r['incumbent'] is not None]
    if di:
        rng=random.Random(932);res=sorted(sum(rng.choices(di,k=len(di)))/len(di) for _ in range(3000));z['interaction']=dict(n=len(di),signed_win_count=sum(di),percentage_points=100*sum(di)/len(di),percentile95_points=[100*res[75],100*res[2924]])
    return z
if __name__=='__main__':
 for s in sys.argv[1:] or ('D','V','X'):
    z=calc(s);print(s,{k:v for k,v in z.items() if k!='cases'});
    if z['done']==z['eligible'] and z['incumbent']['n']==z['eligible']:
        (HERE/'reports'/f'{s}_blend_cross.json').write_text(json.dumps(z,indent=1)+'\n')
