"""Audit the full route→return sequence and matched branching effects in native evaluation."""
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import random
import sys

HERE=Path(__file__).resolve().parent
EVAL=HERE.parent/'evaluation'
SEEDS=(171,172,173)

def read(path):return json.loads(path.read_text())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def fetch(split,arm,scene):
    folder=EVAL/'games'/split/arm/f'scene-{scene:03}'
    attempt=folder/f"attempt-{read(folder/'completed.json')['attempt']}"
    result=read(attempt/'result.json')
    path=attempt/'trajectory.jsonl.gz'
    assert sha(path)==result['trajectory_sha256']
    with gzip.open(path,'rt') as f:rows=[json.loads(l) for l in f]
    assert len(rows)==result['steps'] and result['episode']['complete']
    return rows,result['episode']['outcome']

def chain(window):
    anchor=next((r for r in window if r['route_eligible']),None)
    if anchor is None:return None
    d=anchor['route']
    moved=d['move_accepted']
    phys=moved and d['displaced'] is True
    safer=phys and d['same_roster_observed_lower'] is True
    after=[r for r in window if r['step']>anchor['step'] and r['return_eligible']]
    assert all(r['target']==anchor['target'] and r['owner_tag']==anchor['owner_tag'] and r['phase_prior_accepted_move'] for r in after)
    assert all(r['owner_action']==r['target']+6 and r['native_submissions'][r['owner']]=='accepted' for r in after)
    returned=any(r['bound_attack_reset'] for r in after)
    return dict(step=anchor['step'], id=anchor['invocation'],owner=anchor['owner'],target=anchor['target'],
                bound_return_opportunity=bool(after),bound_reset=returned,accepted_move=moved,displaced=phys,
                predicted_direction=d['lower_move_accepted'],known=d['same_roster_observed_lower'] is not None,
                observed_exposure=d['same_roster_observed_exposure'],actual_safer=safer,
                died_or_roster_changed=not(d['owner_alive'] and d['same_visible_roster']),
                first_return_step=next((r['step'] for r in after if r['bound_attack_reset']),None),
                at_t0=anchor['owner_hp_before'],hp_after=anchor['owner_hp_after'],
                full_chain=safer and returned,all_with_predicted_direction=safer and returned and d['lower_move_accepted'])

def game(rows):
    by_inv=defaultdict(list)
    for r in rows:
        if r['owner'] is not None:by_inv[r['invocation']].append(r)
    samples=[]
    for w in by_inv.values():
        a=chain(w)
        if a is not None:samples.append(a)
    counts=Counter(games=1,invocations=len(by_inv),anchors=len(samples))
    for s in samples:
        for k in ['bound_return_opportunity','bound_reset','accepted_move','displaced','predicted_direction','known','actual_safer','died_or_roster_changed','full_chain','all_with_predicted_direction']:
            counts[k]+=s[k]
    return counts, samples

def compare(a,b,label,records):
    count=Counter(games=1)
    first_anchor=False
    first_diff=False
    for i,(x,y) in enumerate(zip(a,b)):
        for k in ['before_sha256','manager_sha256','masks','base_actions','owner','target','invocation','elapsed','parent_hidden_before_sha256','parent_hidden_after_sha256','route_eligible','owner_position']:
            assert x.get(k)==y.get(k),(label,i,k)
        if x['route_eligible']:
            take=not first_anchor
            first_anchor=True
            diff=x['actions']!=y['actions']
            for tag,trigger in (('first',take),('divergent',diff)):
                if not trigger:continue
                count[tag+'_states']+=1
                if diff:count[tag+'_actions_differ']+=1
                past=[x['route']['standing_exposure'],y['route']['standing_exposure']]
                assert past[0]==past[1] and x['route']['projected_exposure']==y['route']['projected_exposure']
                f=[r['route']['same_roster_observed_exposure'] for r in (x,y)]
                if None not in f:
                    count[tag+'_known']+=1
                    count[tag+'_less_exposed']+=f[1]<f[0]
                    count[tag+'_more_exposed']+=f[1]>f[0]
                    count[tag+'_equal_exposed']+=f[1]==f[0]
                else:
                    count[tag+'_unknown']+=1
                if tag=='divergent':
                    windows=[]
                    for data in (a,b):
                        w=[r for r in data[i:] if r['invocation']==x['invocation']]
                        ret=[r for r in w[1:] if r['return_eligible']]
                        windows.append(dict(return_eligible=bool(ret),bound_reset=any(r['bound_attack_reset'] for r in ret)))
                    gain=(windows[1]['bound_reset']-windows[0]['bound_reset'])
                    count['divergent_bound_reset_gained']+=gain>0
                    count['divergent_bound_reset_lost']+=gain<0
                    records.append(dict(scene=label,step=x['step'],owner=x['owner'],target=x['target'],base=x['owner_action'],
                                        alternative=y['owner_action'],start=past[0],projected=x['route']['projected_exposure'],
                                        observed_after=f,return_by_arm=windows))
        if x['actions']!=y['actions']:
            assert x['route_eligible'] and y['route_eligible']
            first_diff=True
            break
    if not first_diff:
        assert len(a)==len(b)
        count['complete_joint_actions_equal']+=1
    return count

def quantile(a,p):return sorted(a)[round(p*(len(a)-1))] if a else None

def intervals(arms):
    rnd=random.Random(39194)
    scenes=sorted(arms['revised'])
    out={}
    for alt,ref in [('revised','control'),('revised','parent'),('revised','human'),('human','parent')]:
        stats={}
        for num,den in [('full_chain','anchors'),('full_chain','invocations'),('bound_reset','anchors'),('full_chain','actual_safer')]:
            av=[(arms[alt][s][num],arms[alt][s][den]) for s in scenes]
            bv=[(arms[ref][s][num],arms[ref][s][den]) for s in scenes]
            def delta(ids):
                ad=sum(av[i][1] for i in ids);bd=sum(bv[i][1] for i in ids)
                if not ad or not bd:return None
                return sum(av[i][0] for i in ids)/ad-sum(bv[i][0] for i in ids)/bd
            estimate=delta(range(len(av)))
            draws=[]
            for _ in range(3000):
                z=delta(rnd.choices(range(len(av)),k=len(av)))
                if z is not None:draws.append(z)
            stats[num+'_per_'+den]=dict(estimate=estimate,lower=quantile(draws,.025),upper=quantile(draws,.975),draws_with_both_denominators=len(draws))
        out[alt+'_minus_'+ref]=stats
    return out

def run(split):
    n=len(read(EVAL/f'{split}_manifest.json')['episodes'])
    reports={}
    for plan in ['injured','old']:
        total=defaultdict(Counter);scene_am=defaultdict(dict);match_total=defaultdict(Counter);match_ex=defaultdict(list)
        for s in range(1,n+1):
            reference=fetch(split,plan+'_parent_172',s)
            for kind in ['parent','human','control','revised']:
                scene_copy=Counter()
                for seed in ((172,) if kind in ('parent','human') else SEEDS):
                    rows,win=reference if kind=='parent' else fetch(split,f'{plan}_{kind}_{seed}',s)
                    counts,samples=game(rows)
                    counts['wins']=win=='win'
                    scene_copy+=counts
                    if kind!='parent':
                        k=f'{kind}_{seed}'
                        match_total[k]+=compare(reference[0],rows,s,match_ex[k])
                total[kind]+=scene_copy;scene_am[kind][s]=scene_copy
        reports[plan]=dict(counts=total,by_scene=scene_am,paired_differences=intervals(scene_am),
                           matched_prefix=match_total,matched_examples=match_ex)
    (HERE/f'{split}_joint.json').write_text(json.dumps(dict(split=split,scene_count=n,plans=reports),indent=2)+'\n')
    print(split,reports['injured']['counts'])
if __name__=='__main__':
    run(sys.argv[1])
