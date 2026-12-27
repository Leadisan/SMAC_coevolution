"""Post hoc, observation-only access diagnostic on the pilot panel, proposals made without pilot scores.
Measure hypothetical first trigger on K histories with M's assignment rules kept fixed. Compare M histories.
Compare for proposals made before seeing M and after. No new trajectory is generated.
"""
from opportunity_check import at, legacy, assert_paired, OUT, STARTS, DIR, read, run_dir
from pilot_read import checked
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from paper_coev.coev_v13.evidence import _alignment

def one(s):
    history,program=legacy.initial(s)
    p=run_dir(s)/'decisions'
    jobs=[read(f) for f in (DIR/'jobs').glob(f's{s}_dev_pilot2_128_*/job.json')]
    base,=[j for j in jobs if not j['plan']]
    old,=[j for j in jobs if j['plan']==program]
    left=checked(base['tag'])
    right=checked(old['tag'])
    assert_paired(left,right)
    tasks={}
    for branch,group in [('B',read(p/'precommit.json')['2']),('D',read(p/'after_opening.json')['menu'])]:
        for k,v in group.items():tasks[branch+k]=v
    chosen={branch:read(DIR/f'calls/continue_deploy_s{s}_{branch}_2/accepted.json')['answer']['choice'] for branch in 'BD'}
    info={}
    for k,t in tasks.items():
        j,=[q for q in jobs if q['plan']==[dict(row,skill='2') for row in t['rules']]+program and q['lib']['2']['task']==t]
        data=checked(j['tag'])
        assert_paired(data,right)
        info[k]=[]
        for u,v in zip(right['episodes'],data['episodes'],strict=True):
            z=v['planner_telemetry']
            info[k].append((z['entries'].get('2'),int(v['won'])-int(u['won']),v['won']))
    results=[]
    for i,(a,b) in enumerate(zip(left['episodes'],right['episodes'],strict=True)):
        x,y=[u['planner_telemetry']['trace'] for u in (a,b)]
        hor=min(len(x),len(y))-1
        d=next((j for j in range(hor) if x[j]['commands']!=y[j]['commands']),None)
        assert not _alignment(x,y,hor-1 if d is None else d)
        u=at(x,tasks,program,history)
        if d is None:
            assert len(x)==len(y) and all(v['obs']==w['obs'] for v,w in zip(x[:-1],y[:-1],strict=True))
            v=u
        else:v=at(y,tasks,program,history)
        for k in tasks:
            f,g=u.get(k),v.get(k)
            label='new' if g and not f else 'removed' if f and not g else 'different' if f!=g else 'same' if f else 'none'
            first,net,win=info[k][i]
            assert first==(g or {}).get('t')
            if label=='new':assert d is not None and g['t']>d
            results.append(dict(s=s,i=i,arm=k[0],k=k[1],chosen=chosen[k[0]]==k[1],label=label,
             old=f,new=g,net=net,won=int(win),out=''.join('W' if e['won'] else 'L' for e in [a,b]),
             shared=bool(g and g['t']<hor),diverged=d is not None))
    return results
def summarize(rows):
    res=Counter()
    for r in rows:
        k=r['label']
        res.update(n=1,old=int(bool(r['old'])),active=int(bool(r['new'])),net=r['net'],wins=r['won'])
        res[k]+=1
        res[k+'_net']+=r['net']
        res[k+'_save']+=int(r['net']>0)
        res[k+'_lose']+=int(r['net']<0)
        res[k+'_shared']+=r['shared']
        res[k+'_'+r['out']]+=1
        if r['old'] and r['new']:
            res['earlier']+=r['old']['t']>r['new']['t']
            res['later']+=r['old']['t']<r['new']['t']
            res['owner_change']+=r['old']['slots']!=r['new']['slots']
    return dict(res)
if __name__=='__main__':
    ready=[s for s in STARTS if all((DIR/f'calls/continue_deploy_s{s}_{arm}_2/accepted.json').exists() for arm in 'BD')]
    print(ready,flush=True)
    with ProcessPoolExecutor(4) as pool:
        rows=[q for series in pool.map(one,ready) for q in series]
    totals={}
    for a in 'BD':
        for flag in [False,True]:
            sub=[r for r in rows if r['arm']==a and (not flag or r['chosen'])]
            panel=summarize(sub)
            totals[a+('_selected' if flag else '')]=panel
            print(a,flag,{k:v for k,v in panel.items() if '_' not in k or k.startswith('new') or k.endswith('net')})
    (OUT/'compare_access.json').write_text(json.dumps(dict(summary=totals,cases=rows),ensure_ascii=False,indent=1))
