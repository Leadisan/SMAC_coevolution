from concurrent.futures import ThreadPoolExecutor
import gzip,json,math
from pathlib import Path
import numpy as np
import feedback_gate as gate
import experiment as run
HERE=gate.HERE;OLD=gate.OLD
def read_game(split,arm,i):
    h=OLD/'games'/split/arm/f'{i:03d}';d=h/str(gate.archive.read(h/'completion.json')['attempt'])
    w=gate.archive.read(d/'result.json')['episode'];return w,gzip.open(d/'trace.jsonl.gz','rt')
def collect(task):
    s,i=task;original,f=read_game(s,'split_muster',i)
    with f:base=[json.loads(v) for v in f]
    comp=gate.archive.features(list(base[0]['allies'].values()));obs={}
    for arm in sorted(p.name for p in (OLD/'games'/s).iterdir() if p.name!='split_muster'):
        res,f=read_game(s,arm,i);assert original['initial_state_sha256']==res['initial_state_sha256']
        with f:
            for x,line in zip(base,f):
                y=json.loads(line)
                assert x['before']==y['before'] and x['p0']==y['p0'] and x['masks']==y['masks']
                if x['actions']!=y['actions']:
                    obs[arm]={'step':x['step'],'f':gate.attrs(x['allies'],x['visible_enemies'],x['actions'],y['actions'],x['step'],comp),'won':res['outcome']=='win'}
                    break
            else:assert res['outcome']==original['outcome']
    return dict(split=s,i=i,base=original['outcome']=='win',obs=obs)
limits={'step':[6,12,24,40],'giants':[.5,1.5],'melee':[.5,2.5],'stalkers':[.5,1.5,2.5],'diameter':[6,18],
        'alive':[2,3,4],'visible':[2,3,4],'nchange':[1,2],'actor':[4,73],'actor_hp':[45,110,160],'cd':[2,8,14],
        'gap':[2,5,7.5],'toattack':[0],'fromattack':[0],'target_hp':[28,75,160],'old_hp':[24,75,160],'target_type':[4,73],
        'allied_hp':[300,540],'can_follow':[0,1,2]}
def fit(rows,penalty):
    n=len(rows);base=np.array([r['base'] for r in rows],int);candidates=[]
    for arm in sorted({a for r in rows for a in r['obs']}):
        rules=[dict(arm=arm,key='always')]+[dict(arm=arm,key=f,limit=t,below=z) for f,v in limits.items() for t in v for z in [False,True]]
        signatures=set()
        for r in rules:
            times=np.array([o['step'] if (o:=row['obs'].get(arm)) and gate.rule_matches(o['f'],r) else 999 for row in rows])
            mask=times<999
            if mask.sum()<9 or times.tobytes() in signatures:continue
            signatures.add(times.tobytes())
            wins=np.array([row['obs'][arm]['won'] if k else row['base'] for row,k in zip(rows,mask)],int)
            candidates.append((r,times,wins))
    selected=[];current=base.copy();when=np.full(n,999)
    for _ in range(6):
        best=0.;winner=None
        for r,t,w in candidates:
            eligible=t<when
            changed=np.where(eligible,w-current,0)
            gain=changed.sum()-penalty*(.9+math.sqrt(np.count_nonzero(changed))) -(.6 if r['key']!='always' else 0)
            if gain>best:best=gain;winner=(r,t,w,eligible)
        if winner is None:break
        r,t,w,mask=winner;current[mask]=w[mask];when[mask]=t[mask];selected.append(r)
    return selected
def evaluate(rows,rules):
    score=0
    for row in rows:
        o=sorted((row['obs'][r['arm']]['step'],j,r['arm']) for j,r in enumerate(rules) if r['arm'] in row['obs'] and gate.rule_matches(row['obs'][r['arm']]['f'],r))
        score+=row['obs'][o[0][2]]['won'] if o else row['base']
    return score
if __name__=='__main__':
    cache=HERE/'archive_first_differences.json'
    if cache.exists(): rows=gate.archive.read(cache)
    else:
        with ThreadPoolExecutor(3) as pool:rows=list(pool.map(collect,[(s,i) for s in ['D1','D2'] for i in range(1,65)]))
        cache.write_text(json.dumps(rows,separators=(',',':')))
    result={}
    for arm,penalty in [('gate',1.05),('cautious_gate',1.65)]:
        rules=fit(rows,penalty);cv=[]
        for train,test in [(rows[:64],rows[64:]),(rows[64:],rows[:64])]:
            cv.append(evaluate(test,fit(train,penalty)))
        result[arm]=dict(rules=rules,development_wins=evaluate(rows,rules),held_development_half=cv)
    (HERE/'learned_gates.json').write_text(json.dumps(result,indent=2));print(result,flush=True)
    for arm,v in result.items():
        src=HERE/'feedback_gate.py';pins=run.native.read(run.native.arm_path('four_unit'))['sources'].copy()
        for r in v['rules']:pins.update(gate.archive.read(OLD/'arms'/(r['arm']+'.json'))['sources'])
        for q in [src,HERE/'learned_gates.json',HERE/'giant.py',HERE/'archive_tree.py']:pins.update(run.native.frozen(q))
        run.native.write(run.native.arm_path(arm),dict(variant=arm,module=str(src.relative_to(gate.ROOT)),sources=pins))
