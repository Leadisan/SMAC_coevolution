from persistent import job,ProcessPoolExecutor
from experiment import HERE,native
from assess import game
from blend_study import get
import math,sys,gzip,json

def locate(ep,rows):
    profiles=ep['balance_audit']['profiles'];rad={k['unit_type_id']:k['shared_attributes']['radius'] for k in profiles.values()};reach={4:7.,74:6.}
    for r in rows:
        if len(r['allies'])!=1 or len(r['visible_enemies'])!=1:continue
        a,u=next(iter(r['allies'].items()));e,v=next(iter(r['visible_enemies'].items()));i=int(a[1:]);j=int(e[1:]);typ=u[0]
        if typ not in reach or u[4]>8:continue
        p=math.dist(u[1],v[1]);my=reach[typ]+rad[typ]+rad[v[0]];old=r['actions'][i];new=old
        if p<=my+.001 and r['masks'][i][j+6]:new=6+j
        elif p<=my+.01 or (u[0]==v[0] and p<my+1.35):new=1
        if new!=old:return {'step':r['step'],'actor':a,'target':e,'old':old,'new':new}

def wrapped(s,i,types):
    if 'colossus' not in types:return game(s,'four_unit',i,True)
    v=get(s,'covered_blend',i)
    if not v:return None
    result,folder=v
    return result['episode'],[json.loads(x) for x in gzip.open(folder/'trace.jsonl.gz','rt')]

if __name__=='__main__':
    for split in ('D','V'):
        for i in native.read(HERE/f'solo_eligible_{split}.json')['eligible']:
            e,rows=game(split,'four_unit',i,True);c,branch=game(split,'solo_edge',i,True)
            actual=next((r['step'] for r,q in zip(rows,branch) if r['actions']!=q['actions']),None);det=locate(e,rows);assert actual==(det and det['step']),(split,i,actual,det)
    src=native.read(native.arm_path('giant_cover_switch'))['sources'].copy()
    for name in ('last_window_join.py','solo_window.py','micro.py'):src.update(native.frozen(HERE/name))
    arm='last_window_join';native.write(native.arm_path(arm),{'module':str((HERE/'last_window_join.py').relative_to(native.ROOT)),'variant':arm,'sources':src})
    jobs=[];cases={}
    for split in ('D','V','X'):
        cases[split]=[]
        for i,ep in enumerate(native.read(native.manifest(split))['episodes'],1):
            types=ep['episode_config']['team_gen']['ally_team'];shared=wrapped(split,i,types);assert shared,(split,i)
            b,rows=shared;op=locate(b,rows)
            if op:
                cases[split].append(dict(scene=i,seed=b['sc2_seed'],**op));jobs.append((split,arm,i))
    native.write(HERE/'last_join_frozen_opportunities.json',{'opportunities':cases,'training':'Frozen unchanged solo_edge from original D applied on top of new deployment. Passive difference detector exactly recovered every actual first branch across all 37 old D/V eligible matches; include all role-bound actual-action windows of D,V,X and complete each through terminal.'})
    print({s:len(c) for s,c in cases.items()},flush=True)
    with ProcessPoolExecutor(2) as pool:
        for _ in pool.map(job,jobs):pass
    print('complete',len(jobs),flush=True)
