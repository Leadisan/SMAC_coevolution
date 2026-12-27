"""Fixed, paired summaries. Any router is a deterministic choice on a public opening class."""
import itertools
from collections import Counter
from paper_coev.protocol import assert_paired
from .contracts import canonical,CELLS
from .common import require

def codes(available):
    return [canonical(v) for n in range(len(available)+1) for v in itertools.combinations(canonical(available),n)]

def tel(e):return e['planner_telemetry']

def group(e):return tel(e)['opening_cell']

def route(grid,plan):
    for v in grid.values():assert_paired(v,grid[''])
    episodes=[grid[plan[group(e)]]['episodes'][i] for i,e in enumerate(grid['']['episodes'])]
    require(all(group(e)==group(b) for e,b in zip(episodes,grid['']['episodes'])),'reset-dependent route changed')
    return dict(episodes=episodes,wins=sum(e['won'] for e in episodes),n=len(episodes))

def by(e):
    return ['all',group(e),group(e).split('_')[0]]+([tel(e)['roster']] if tel(e)['roster'] in ['2s3z','3s2z'] else [])

def snapshot(e):
    t=tel(e)
    return dict(cell=group(e),roster=t['roster'],win=e['won'],first_loss=t['first_loss'],contact=t['contact'],
        release=t['release'],entered=t['entries'],steps=t['skill_step_counts'],A=t['attacks'],
        hp16=t['snapshots']['16']['hp'],trace=t['trace'][:4])

def diagnosis(data):
    rows={}
    examples={}
    for e in data['episodes']:
        t=tel(e)
        for k in by(e):
            a=rows.setdefault(k,Counter())
            a.update(n=1,wins=e['won'],losses=1-e['won'],early_loss=int(t['first_loss'] is not None and t['first_loss']<=16),
                parallel_games=int(t['parallel_steps']>0),no_contact=int(t['contact'] is None))
            for step,p in t['snapshots'].items():
                a['hp'+step]+=p['hp']
                if step=='16':a.update(ready16=p['ready'],exposed16=p['exposed'])
            a.update(radius8=t['snapshots']['8']['radius'],A=sum(t['attacks'].values()))
            for ability in 'MFR':
                a['used_'+ability]+=int(ability in t['entries'])
        if not e['won'] and group(e).split('_')[0] not in examples:
            examples[group(e).split('_')[0]]=snapshot(e)
    for a in rows.values():
        for k in ['radius8','hp8','hp16','hp24','A','ready16','exposed16']:
            a['mean_'+k]=round(a.pop(k)/a['n'],3)
    return dict(groups=rows,first_loss_examples=examples)

def pairs(a,b,skill=None,brief=False):
    assert_paired(a,b)
    rows={}
    examples={}
    measures=Counter()
    for u,v in zip(a['episodes'],b['episodes']):
        t,p=tel(u),tel(v)
        dn=int(u['won'])-int(v['won'])
        diff=int(t['actions_sha256']!=p['actions_sha256'])
        require(group(u)==group(v) and t['roster']==p['roster'],'pair mismatch')
        for k in by(u):
            r=rows.setdefault(k,Counter())
            r.update(n=1,wins=u['won'],saved=int(dn>0),lost=int(dn<0),net=dn,changed=diff)
        if skill is not None:
            if skill in t['entries']:
                at=t['entries'][skill]
                proxy=[]
                for tr in t['trace']:
                    if tr['step']==at:proxy.append(tr)
                require(proxy,'missing first role trace')
                measures.update(active=1,changed=diff,steps=t['skill_step_counts'][skill],
                    attacks=t['attacks'].get(skill,0),parallel=t['parallel_steps'],
                    saved=int(dn>0),lost=int(dn<0))
                for step in ('8','16','24'):
                    for x in ('hp','ready','alive','radius','exposed'):
                        measures['d_'+x+step]+=t['snapshots'][step][x]-p['snapshots'][step][x]
            else:require(not diff,'inactive overlay changed behavior')
        if dn and dn not in examples:examples[dn]=dict(new=snapshot(u),old=snapshot(v))
    if brief:return {k:[x['wins'],x['saved'],x['lost'],x['n']] for k,x in rows.items()}
    means={k:round(v/max(1,measures['active']),3) if k.startswith('d_') else v for k,v in measures.items()}
    return dict(groups=rows,active_unit=means,examples={('save' if k>0 else 'loss'):e for k,e in examples.items()})

def matrix(grid,plan,k):
    current=route(grid,plan)
    table={a or 'base':pairs(v,current,brief=True) for a,v in grid.items()}
    changes={}
    for combo in grid:
        if k in combo:
            old=combo.replace(k,'')
            changes[old or 'base']=pairs(grid[combo],grid[old],brief=True)
    return dict(columns=['wins','saved','lost','games'],vs_current=table,marginal_new_by_old_combo=changes)
