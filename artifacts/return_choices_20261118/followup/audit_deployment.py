"""Independently recompute paired whole-game metrics from zipped native logs and replays."""
from collections import Counter
import json
from pathlib import Path
import random
import sys
from games import HERE,STUDY,arm_path,read,read_rows,file_hash,verify_replay,sources,selected,verify,CORE,BEFORE
from followup_choice import applies

def inspect(scene,arm):
    p=arm_path(scene,arm)
    data=read(p/'result.json')
    rows=read_rows(p)
    info=data['episode']
    assert sources(arm)==data['sources'] and info['complete'] and len(rows)==info['steps']
    assert data['trajectory_sha256']==file_hash(p/'trajectory.jsonl.gz')
    assert data['archive']==verify_replay(p/'episode.SC2Replay',len(rows))
    assert info['replay_sha256']==data['archive']['replay_sha256']
    action,predicate=selected(arm)
    observed=set()
    anchors=[]
    for i,r in enumerate(rows):
        assert r['step']==i+1 and all(r['masks'][unit][act] for unit,act in enumerate(r['actions']))
        if not r['anchor']:
            assert r['execution'] in ('immediate','walker','team_rule')
            continue
        a=r['anchor']
        assert a['invocation'] not in observed
        observed.add(a['invocation'])
        assert a['rule_action']==r['base_actions'][r['owner']] and a['target']==r['target'] and r['phase_eligible']
        condition=bool(predicate and applies(predicate,a))
        command=(1 if action=='wait' else a['rule_action']) if condition else a['target']+6
        assert r['owner_action']==command and r['execution']==(action if condition else 'immediate')
        if condition and action=='switch':
            assert command>=6 and command!=r['bound_target_action'] and command in a['legal_attacks']
        anchors.append(dict(step=r['step'],invocation=a['invocation'],sc2_seed=info['sc2_seed'],fires=condition))
    assert len(anchors)==data['anchored_calls']
    assert [a['step'] for a in anchors if a['fires']]==[x['step'] for x in data['executions']]
    return data,rows,anchors

def build(arm):
    decision=read(STUDY/'model/followup_frozen.json')
    assert decision['status']=='frozen'
    seen=Counter()
    scene_reports=[]
    manifest=read(HERE/'confirmation_manifest.json')
    changes=[]
    for scene,record in enumerate(manifest['episodes'],1):
        ref,rr,ra=inspect(scene,'reference')
        alt,ar,aa=inspect(scene,arm)
        re,ae=ref['episode'],alt['episode']
        assert re['scenario_sha256']==ae['scenario_sha256']==record['sha256']
        assert re['sc2_seed']==ae['sc2_seed']==record['sc2_seed'] and re['initial_state_sha256']==ae['initial_state_sha256']
        first=None
        for old,new in zip(rr,ar):
            verify(old,new,BEFORE)
            if old['actions']==new['actions']:
                verify(old,new,CORE+('native_outcome_after',))
            else:
                assert old['anchor'] and new['anchor'] and old['execution']=='immediate' and new['execution']==selected(arm)[0]
                assert all(old['actions'][j]==new['actions'][j] for j in range(5) if j!=new['owner'])
                first=new['step']
                break
        assert first==(alt['first_joint_difference'] or {}).get('step')
        if first is None: assert len(rr)==len(ar) and re['outcome']==ae['outcome']
        diff=int(ae['outcome']=='win')-int(re['outcome']=='win')
        hits=[a for a in aa if a['fires']]
        ref_hits=sum(applies(selected(arm)[1],r['anchor']) for r in rr if r['anchor'])
        seen.update(reference_wins=int(re['outcome']=='win'),deployed_wins=int(ae['outcome']=='win'),win_gained=int(diff>0),
                    win_lost=int(diff<0),win_tied=int(diff==0),both_win=int(re['outcome']==ae['outcome']=='win'),
                    both_nonwin=int(re['outcome']!='win' and ae['outcome']!='win'),
                    used_scenes=int(bool(hits)), changed_games=int(first is not None), reference_anchors=len(ra),
                    reference_would_fire=ref_hits, deployed_anchors=len(aa), deployed_interventions=len(hits),
                    without_eligible_scene=int(not aa),without_trigger_scene=int(not hits))
        changes.append(diff)
        scene_reports.append(dict(scene=scene,seed=record['sc2_seed'],reference=re['outcome'],candidate=ae['outcome'],
                                  candidates=len(aa),triggered=len(hits),reference_would_fire=ref_hits,first_difference=alt['first_joint_difference']))
    n=len(changes)
    assert n==24
    rng=random.Random(240931)
    sims=sorted(sum(rng.choices(changes,k=n))/n for _ in range(20000))
    paired=seen['win_gained']+seen['win_lost']
    import math
    p=min(1.,2*sum(math.comb(paired,x) for x in range(min(seen['win_gained'],seen['win_lost'])+1))/(2**paired))
    out=dict(status='complete',candidate_arm=arm,decision_source=('GLM frozen before confirmation' if arm=='candidate' else 'human prespecified exploratory challenge; GLM retained immediate'),
             action=selected(arm)[0],predicate=selected(arm)[1],independent_complete_scenes=n,
             reference_games=n,candidate_games=n,replays_verified=2*n,
             counts=dict(seen),win_difference=sum(changes)/n,percentile_bootstrap_95=[sims[500],sims[19499]],
             paired_two_sided_exact_p=p,sources=sources(arm),rows=scene_reports)
    p=HERE/'deployment_results.json'
    content=json.dumps(out,ensure_ascii=False,indent=2)+'\n'
    if p.exists(): assert p.read_text()==content
    else: p.write_text(content)
    print({k:v for k,v in out.items() if k not in ('rows','sources')})
if __name__=='__main__':
    record=read(STUDY/'model/followup_frozen.json')
    build('candidate' if record['decision']=='test' else 'challenge_switch')
