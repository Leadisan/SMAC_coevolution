"""Audit individual SC2 results, full joint-action prefixes, first changed unit and actual follow-up."""
from collections import Counter
import gzip
import json
from pathlib import Path
from runner import HERE, OLD, BASE, SPLITS, native
from importlib.util import spec_from_file_location,module_from_spec
feature_spec=spec_from_file_location("dual_protoss_audit_features",HERE/"features.py")
audit_features=module_from_spec(feature_spec);feature_spec.loader.exec_module(audit_features)
hp=audit_features.hp

def entire(root,split,arm,i,archive=False):
    home=root/'games'/split/arm/f'{i:03d}'
    receipt=native.read(home/('completion.json' if archive else 'complete.json'))
    loc=home/str(receipt['attempt'])
    path=loc/'result.json';result=native.read(path);e=result['episode']
    assert e['complete'] and e['balance_audit']['passed']
    assert native.sha(path)==receipt['sha' if archive else 'result']
    assert native.sha(loc/'trace.jsonl.gz')==result['trace_sha']
    assert native.sha(loc/'episode.SC2Replay')==e['replay_sha256']
    assert result['arm_sha']==native.sha((root/'arms')/f'{arm}.json')
    assert result['manifest_sha']==native.sha(root/'manifests'/f'{split}.json')
    with gzip.open(loc/'trace.jsonl.gz','rt') as f:
        rows=[json.loads(line) for line in f]
    assert len(rows)==e['steps'] and rows[-1]['done']
    return e,rows,path

def compare(base,candidate):
    e,orig,_=base;other,alter,_=candidate
    for k in ('sc2_seed','scenario_sha256','initial_state_sha256'):assert e[k]==other[k]
    meta=[t.get('tactic',{}) for t in alter]
    offered=sum(bool(m.get('offers')) for m in meta)
    accepted=next((m['held'] for m in meta if m.get('held')),None)
    handoff=[m['handoff'] for m in meta if m.get('handoff')]
    initiated=any(m.get('entry') for m in handoff)
    trajectory=dict(seed=e['sc2_seed'],old=e['outcome'],new=other['outcome'],tree_offered=bool(offered),tree_accepted=accepted,new_skill_trigger=initiated,changed=False)
    for j,(x,y) in enumerate(zip(orig,alter)):
        assert all(x[k]==y[k] for k in ('before','masks','p0','allies','visible_enemies')),(e['sc2_seed'],j)
        if x['actions']==y['actions']:continue
        agents=[a for a in x['allies'] if x['actions'][int(a[1:])]!=y['actions'][int(a[1:])]]
        stop=min(len(orig)-1,len(alter)-1,j+4)
        def ally_left(rows):
            return round(sum(hp(v) for v in rows[stop]['allies'].values()),3)
        def shots(rows):
            return sum(rows[t+1]['allies'][a][4]>max(0,rows[t]['allies'][a][4]-8)+.5 for t in range(j,stop) for a in agents if a in rows[t]['allies'] and a in rows[t+1]['allies'])
        trajectory.update(changed=True,first_step=x['step'],changed_units=agents,first_orders=[x['actions'],y['actions']],meta=y.get('tactic'),next_four_ally_hp=[ally_left(orig),ally_left(alter)],next_four_actor_firings=[shots(orig),shots(alter)],first_observations={a:x['allies'][a] for a in agents})
        break
    else:
        assert len(orig)==len(alter) and e['outcome']==other['outcome']
    return trajectory

def summarize(rows):
    return dict(n=len(rows),base=sum(r['old']=='win' for r in rows),win=sum(r['new']=='win' for r in rows),draw=sum(r['new']=='draw' for r in rows),gain=sum(r['old']!='win' and r['new']=='win' for r in rows),loss=sum(r['old']=='win' and r['new']!='win' for r in rows),changed=sum(r['changed'] for r in rows),handoff_trigger=sum(r['new_skill_trigger'] for r in rows),tree_eligible=sum(r['tree_offered'] for r in rows),tree_accept=sum(bool(r['tree_accepted']) for r in rows))

def decide():
    arms=('raw','guarded');cases={a:[] for a in arms}
    for i in range(1,25):
        old=entire(OLD,'learn',BASE,i,True)
        for a in arms:
            cand=entire(HERE,'learn',a,i);cases[a].append(compare(old,cand))
    sums={a:summarize(rows) for a,rows in cases.items()}
    # Positive wins first, prevent loss of incumbent wins second, more conservative actor handling third.
    pick=max(arms,key=lambda a:(sums[a]['win'],-sums[a]['loss'],a=='guarded'))
    native.write(HERE/'development_pairs.json',dict(summary=sums,cases=cases))
    native.write(HERE/'skill.json',dict(variant=pick,selection='paired wins on first 24 archived learn starts; tie fewer lost wins then guard',summary=sums))
    print(pick,sums)

def audit(splits,arms,n,name):
    role={BASE:'baseline','initiative':'new_skill','dispatch':'old_library_tree','combined':'both'}
    rows=[];pooled={a:[] for a in arms if a!=BASE};groups={}
    seen=set();seen_initial=set();seen_scenarios=set()
    for split in splits:
        manifests=native.read(native.manifest(split));groups[split]={}
        slices={a:[] for a in pooled}
        for i in range(1,n+1):
            current={a:entire(HERE,split,a,i) for a in arms};base=current[BASE];ep=manifests['episodes'][i-1]
            e=base[0]
            assert e['sc2_seed']==ep['sc2_seed'] and e['scenario_sha256']==ep['sha256']
            assert e['sc2_seed'] not in seen and e['scenario_sha256'] not in seen_scenarios and e['initial_state_sha256'] not in seen_initial
            seen.add(e['sc2_seed']);seen_initial.add(e['initial_state_sha256']);seen_scenarios.add(e['scenario_sha256'])
            for a,(e,trace,path) in current.items():
                rows.append(dict(seed=e['sc2_seed'],arm=a,role=role[a],outcome=e['outcome'],initial=e['initial_state_sha256'],scenario=e['scenario_sha256'],result_path=str(path.relative_to(HERE)),split=split))
                if a!=BASE:slices[a].append(compare(base,current[a]))
        for a,v in slices.items():groups[split][a]=summarize(v);pooled[a].extend(v)
    out=dict(arms={a:role[a] for a in arms},groups=groups,pooled={a:summarize(v) for a,v in pooled.items()},cases=pooled)
    native.write(HERE/f'{name}_rows.json',rows);native.write(HERE/f'{name}_audit.json',out)
    print(out['pooled'])
    return out

if __name__=='__main__':
    import sys
    if sys.argv[1]=='select':decide()
    elif sys.argv[1]=='pilot':audit(SPLITS,[BASE,'initiative','dispatch','combined'],8,'native')
    elif sys.argv[1]=='confirm':audit(('confirmA','confirmB','confirmC'),[BASE,'combined'],100,'confirmation')
