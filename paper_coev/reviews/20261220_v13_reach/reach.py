"""Offline V13 public-state readback. See DEFINITIONS.md for fixed windows and caveats."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import struct

for var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[var]='1'
import numpy as np

OUT=Path(__file__).resolve().parent
R=OUT.parents[1]/'runs/bicoskill_v13_1m_s6100'
EXP, UNIT = 'explore_192', 'unit2_128'
SEEDS=list(range(6100,6900,100))
PROTOCOL='60d0c40dcf761536a82506fd28932b9042b97c9ae2daeaf97513e4ec6c9b73ce'
def read(f):return json.loads(f.read_bytes())
def sha(b):return hashlib.sha256(b).hexdigest()
def digest(x):return sha(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode())


def events(trace, unbounded=False):
    # No roles, commands, rewards, game outcomes or future states determine a window.
    out={}
    contact=loss=dip=None
    recent=[]
    for t,q in enumerate(trace):
        z=q['route_inputs']
        live=[i for i,v in enumerate(z['alive']) if v]
        seen=[j for j,h in enumerate(q['enemy']) if h>=0]
        if seen and contact is None:contact=t
        if len(live)<5 and loss is None:loss=t
        if len(live)<4:break
        shots={j:{i for i in live if q['legal'][i] & (1<<j)} for j in seen}
        triples=[j for j,m in shots.items() if len(m)>=3]
        if len(live)==5:
            if not triples:continue
            recent.append(t)
            if unbounded or t<contact+12:
                out.setdefault('T',dict(t=t,foe=triples[0],allies=sorted(shots[triples[0]])))
                for j in triples:
                    for k,support in shots.items():
                        if k==j or len(support)<2 or len(shots[j] | support)<5:continue
                        # Select the pair from those unable to hit j first.
                        pair=sorted(support,key=lambda i:(i in shots[j],i))[:2]
                        others=sorted(set(live)-set(pair))
                        assert set(others)<=shots[j]
                        out.setdefault('S',dict(t=t,targets=[j,k],trio=others,pair=pair))
        else:
            if recent and (unbounded or (loss-recent[-1]<=4 and t<loss+8)):
                if not triples and dip is None:dip=t
                if triples and dip is not None:
                    out.setdefault('R',dict(t=t,prior=recent[-1],loss=loss,dip=dip,
                                            foe=triples[0],allies=sorted(shots[triples[0]])))
            if 'P' not in out:
                for j,ids in shots.items():
                    weak=[i for i in sorted(ids) if z['vit'][i]<=.50 and z['nearest'][i]<=.50]
                    strong=[i for i in sorted(ids) if z['vit'][i]>=.75]
                    for front in weak:
                        for cover in strong:
                            for k,others in shots.items():
                                third=others-{front,cover}
                                if k!=j and third:
                                    out.setdefault('P',dict(t=t,front=front,cover=cover,third=min(third),
                                        targets=[j,k],vit=[z['vit'][front],z['vit'][cover]],
                                        pressure=z['nearest'][front]))
    return out


def compact(e,case):
    assert e['case_id']==case['case_id'] and e['seed']==case['seed'] and e['strict_restart'] is True
    t=e['planner_telemetry']
    tr=t['trace']
    assert len(tr)==e['ep_len']+1 and not tr[-1]['commands']
    summary=[]
    h=hashlib.sha256()
    for j,q in enumerate(tr[:-1]):
        assert q['step']==j and q['prefix']==h.hexdigest()[:16]
        assert all(mask & (1<<a) for mask,a in zip(q['avail'],q['commands'],strict=True))
        h.update(struct.pack('<5q',*q['commands']))
        summary.append((q['obs'],q['prefix'],q['commands'],q['roles']))
    assert h.hexdigest()==t['actions_sha256']
    fixed, any_time=events(tr[:-1]),events(tr[:-1],True)
    assert set(fixed)<=set(any_time)
    return dict(start=[e['case_id'],e['seed'],e['initial_state_hash']],won=bool(e['won']),
                eliminated=(not e['won'] and tr[-1]['alive']==0), events=fixed, any_time=any_time,
                frames=summary,cell=t['opening_cell'],roster=t['roster'])


def first_diff(before,after):
    assert before['start']==after['start']
    a,b=before['frames'],after['frames']
    for j,(x,y) in enumerate(zip(a,b)):
        if x[:2]!=y[:2]:return None,False
        if x[2]!=y[2]:
            units=[i for i in range(5) if x[2][i]!=y[2][i]]
            return dict(t=j,units=units,roles=[y[3][i] for i in units],
                        before=x[2],after=y[2],obs=y[0],prefix=y[1]),True
    return None,len(a)==len(b)


def compare(data,old,new,s,oldtag,newtag):
    detail=data.setdefault('per_seed',{}).setdefault(str(s),{})
    paired=Counter()
    detail['paired']=paired
    all_keys='TSPR'
    changes={k:[] for k in all_keys}
    for k in all_keys:detail[k]=Counter()
    for i,(x,y) in enumerate(zip(old,new,strict=True)):
        d,ok=first_diff(x,y)
        paired.update(n=1,wins_before=x['won'],wins_after=y['won'],changed=d is not None,
                      unaligned=not ok,saved=y['won'] and not x['won'],lost=x['won'] and not y['won'])
        for k in all_keys:
            a=x['events'].get(k); b=y['events'].get(k)
            delta=int(bool(b))-int(bool(a))
            changes[k].append(delta)
            count=detail[k]
            count.update(n=1,before=bool(a),after=bool(b),net=delta,added=delta>0,removed=delta<0)
            any_a,any_b=k in x['any_time'],k in y['any_time']
            count.update(unbounded_before=any_a,unbounded_after=any_b,unbounded_added=any_b and not any_a,
                         unbounded_removed=any_a and not any_b)
            if not delta:continue
            phase='added' if delta>0 else 'removed'
            info=b if delta>0 else a
            earlier=d is not None and d['t']<info['t']
            count[phase+'_prior_diff']+=int(earlier)
            count[phase+'_prior_skill2']+=int(earlier and '2' in d['roles'])
            pattern=('W' if x['won'] else 'L')+('W' if y['won'] else 'L')
            count[phase+'_'+pattern]+=1
            if delta>0:
                count.update(added_after_eliminated=y['eliminated'],
                             added_both_eliminated=x['eliminated'] and y['eliminated'],
                             added_no_prior_unbounded=not any_a,
                             added_both_eliminated_no_prior_unbounded=not any_a and x['eliminated'] and y['eliminated'])
            if not y['won']:count[phase+'_still_no_win']+=1
            if earlier:
                ex=data.setdefault('examples',{}).setdefault(k,{})
                example=dict(seed=s,index=i,start=y['start'],cell=y['cell'],roster=y['roster'],
                    old_tag=oldtag,new_tag=newtag,divergence=d,event=info,
                    before_any=x['any_time'].get(k),after_any=y['any_time'].get(k),
                    both_eliminated=x['eliminated'] and y['eliminated'])
                ex.setdefault(phase+'_'+pattern,example)
                if delta>0 and not any_a and example['both_eliminated']:
                    ex.setdefault('added_only_in_new_both_eliminated',example)
    for k in all_keys:data.setdefault('_matrix',{}).setdefault(k,[]).append(changes[k])


def finish(group):
    stats={}
    for key in ('paired',*'TSPR'):
        totals=Counter()
        for s in SEEDS:totals.update(group['per_seed'][str(s)][key])
        stats[key]=dict(totals)
    for k,x in group.pop('_matrix').items():
        x=np.asarray(x)
        assert x.shape[0]==len(SEEDS) and int(x.sum())==stats[k]['net']
        rng=np.random.default_rng(20261220)
        means=[]
        for _ in range(50):
            seeds=rng.integers(0,len(SEEDS),(200,len(SEEDS)))
            cases=rng.integers(0,x.shape[1],(200,x.shape[1]))
            means.extend(x[seeds[:,:,None],cases[:,None,:]].mean(axis=(1,2))*100)
        stats[k].update(mean_pp=round(100*float(x.mean()),3),
                        ci95_pp=np.percentile(means,[2.5,97.5]).round(3).tolist(),
                        seed_net=x.sum(1).tolist())
    group['totals']=stats


def main():
    assert sha((OUT/'DEFINITIONS.md').read_bytes())==PROTOCOL
    panels={n:read(R/'panels'/f'{n}.json') for n in (EXP,UNIT)}
    for p in panels.values():assert digest(p['cases'])==p['sha256']
    assert not {c['seed'] for c in panels[EXP]['cases']} & {c['seed'] for c in panels[UNIT]['cases']}
    refs={}
    audit={}
    groups={k:{} for k in ('base_to_r1','r1_to_new','r1_to_actual','r1_to_new_unit')}
    for s in SEEDS:
        folder=R/'seeds'/f's{s}'/'decisions'
        record=read(folder/'D_plan2.json')
        h=record['history']
        t=record['sources']
        initial=read(folder/'initial.json')['sources']
        assert initial==dict(base=t['base'],incumbent=t['old'])
        tags=dict(base=t['base'],r1=t['old'],new=t[h['gate']],actual=record['finaltag'],
                  unit_old=t['unit_old'],unit_new=t['unit_new'])
        jobs={}; cache={}; receipts={}
        for key,tag in tags.items():
            name=UNIT if key.startswith('unit') else EXP
            assert re.fullmatch(f's{s}_dev_{name}_[0-9a-f]{{16}}',tag)
            root=R/'jobs'/tag
            j=jobs[key]=read(root/'job.json')
            assert j['tag']==tag and j['kind']=='dev' and j['panel']==name and j['seed']==s
            if tag in cache:continue
            raw=(root/'result.json').read_bytes()
            receipt=read(root/'ok.json')
            assert receipt==dict(sha=sha(raw),job=digest(j),code=0)
            receipts[tag]=receipt['sha']
            rec=json.loads(raw)
            p=panels[name]
            assert rec['job_sha']==digest(j) and rec['panel_sha256']==j['panel_hash']==p['sha256']
            assert rec['outcomes']==[e['won'] for e in rec['episodes']] and rec['wins']==sum(rec['outcomes'])
            assert sum(e['ep_len'] for e in rec['episodes'])==rec['steps']['dev_eval']==sum(rec['steps'].values())
            cache[tag]=[compact(e,c) for e,c in zip(rec['episodes'],p['cases'],strict=True)]
            starts=[e['start'] for e in cache[tag]]
            assert refs.setdefault(name,starts)==starts
            del rec,raw
        assert all(j['base']==jobs['base']['base'] for j in jobs.values())
        assert not jobs['base']['lib'] and not jobs['base']['plan']
        assert jobs['r1']['plan']==h['previous'] and jobs['actual']['plan']==h['plan']
        assert all(jobs[k]['lib']['1']==jobs['r1']['lib']['1'] for k in ['new','actual'])
        actor=jobs['new']['lib']['2']
        assert actor['router']==h['gates'][h['gate']]
        assert jobs['new']['plan']==[dict(r,skill='2') for r in actor['task']['rules']]+h['previous']
        if '2' in jobs['actual']['lib']:assert jobs['actual']['lib']['2']==actor
        for a,b in [('unit_old','r1'),('unit_new','new')]:
            for k in ('base','plan','lib'):assert jobs[a][k]==jobs[b][k]
        print("Verified seed",s,flush=True)
        audit[s]=dict(choice=h['choice'],nomination=h['selection']['choice'],gate=h['gate'],
                      confirm_net=h['confirm']['net'],tags=tags,verified_sha=receipts)
        for label,x,y in [('base_to_r1','base','r1'),('r1_to_new','r1','new'),
                          ('r1_to_actual','r1','actual'),('r1_to_new_unit','unit_old','unit_new')]:
            compare(groups[label],cache[tags[x]],cache[tags[y]],s,tags[x],tags[y])
    for g in groups.values():finish(g)
    result=dict(protocol=PROTOCOL,panels={n:p['sha256'] for n,p in panels.items()},audit=audit,groups=groups)
    (OUT/'reach.json').write_text(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+'\n')
    for name,g in groups.items():print(name,g['totals'])


if __name__=='__main__':main()
