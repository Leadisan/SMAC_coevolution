"""Recompute prefixes, labels, and gains from native game records independent of the branch runner."""
import gzip
import json
from collections import Counter
from pathlib import Path
import hashlib

ROOT=Path(__file__).resolve().parents[1]

def read(p):return json.loads(p.read_text())

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def scene_ids(split):
    return list(range(1,len(read(ROOT/'scenes'/f'{split}_manifest.json')['episodes'])+1))

def trace(path, source=None):
    meta=read(path/'result.json')
    episode=meta['episode']
    raw=path/'trajectory.jsonl.gz'
    replay=path/'episode.SC2Replay'
    assert sha(raw)==meta['trajectory_sha256'] and sha(replay)==meta['archive']['replay_sha256']==episode['replay_sha256']
    with gzip.open(raw,'rt') as f:rows=[json.loads(l) for l in f]
    assert meta['source_sha256']==sha(source or ROOT/'native/run.py')
    if 'replay_verified' in meta: assert meta['replay_verified']
    assert episode['complete'] and rows[-1]['terminated'] and len(rows)==episode['steps']
    assert episode['info']['battle_won']==(episode['outcome']=='win')
    assert meta['archive']['game_loops']==2+8*len(rows) and meta['archive']['game_version']=='4.10.0.75689'
    for i,row in enumerate(rows,1):
        assert i==row['step'] and all(row['masks'][j][act] for j,act in enumerate(row['actions']))
        assert not row['observation_errors']
    return meta,rows

def confirm_values(anchor,end,meta,rows):
    i=anchor['step']-1
    who,which=anchor['owner'],anchor['target']
    four=rows[i:i+4]
    start=four[0]['native_outcome_before']; finish=four[-1]['native_outcome_after']
    caps=meta['caps']; ac, ec=caps['ally'],caps['enemy']
    e=meta['episode']
    assert end['action_at_fork']==four[0]['actions'][who] and end['submission']=='accepted'
    assert end['outcome']==e['outcome'] and end['steps']==len(rows)
    assert end['local_steps']==len(four) and end['owner_alive_t4']==(finish['ally_hp'][who]>0)
    assert end['owner_tag']==anchor['owner_tag'] and end['target_tag']==anchor['target_tag']
    assert end['trajectory_sha256']==meta['trajectory_sha256']
    for pre,suffix in [(start,'t0'),(finish,'t4')]:
        values={'owner_hp_ratio':pre['ally_hp'][who]/ac[who], 'bound_hp_ratio':pre['enemy_hp'][which]/ec[which],
                'team_hp_ratio':sum(pre['ally_hp'])/sum(ac),'enemy_team_hp_ratio':sum(pre['enemy_hp'])/sum(ec)}
        for key,val in values.items():
            assert abs(end[key+'_'+suffix]-val)<1e-8 and -.00001<=val<=1.00001
    # The actor receives effective HP rounded to two decimals by bridge/policy.py.
    assert round(start['ally_hp'][who],2)/ac[who] == anchor['owner_hp_ratio']
    assert round(start['enemy_hp'][which],2)/ec[which] == anchor['bound_hp_ratio']
    alt=anchor['alternate_action']
    if alt is not None:
        target=alt-6
        end['alternate_target_hp_ratio_t4']=finish['enemy_hp'][target]/ec[target]
    end['action_sequence_t4']=[r['actions'][who] for r in four]

def audit(split,anchors,pairs):
    manifest=read(ROOT/'scenes'/f'{split}_manifest.json')['episodes']
    data=ROOT/'native'/split
    refs={}
    totals=Counter()
    checks={}
    first_rows={}
    for scene in scene_ids(split):
        meta,rows=trace(data/f'scene-{scene:03}'/'reference')
        assert meta['episode']['scenario_sha256']==manifest[scene-1]['sha256'] and meta['episode']['sc2_seed']==manifest[scene-1]['sc2_seed']
        if split=='discovery':
            assert meta['historical_reference_reproduced']
        refs[scene]=(meta,rows)
        totals['native_games']+=1
        totals['native_decisions']+=len(rows)
        moved=False; prior=None; detected=set()
        for row in rows:
            inv=row['invocation']
            if inv!=prior:
                moved=False
                prior=inv
            owner=row['owner']
            eligible=owner is not None and moved and row['owner_cd']<=8 and bool(row['masks'][owner][6+row['target']])
            assert bool(eligible)==row['phase_eligible']
            if eligible and inv not in detected:
                detected.add(inv)
                anchor=anchors[scene,row['step']]
                assert row['anchor'] and row['execution']=='immediate'
                assert all(row['anchor'][k]==v for k,v in anchor.items() if k in row['anchor'])
                assert row['anchor']['owner_tag']==anchor['owner_tag']
                assert row['actions'][owner]==6+anchor['target']
                first_rows[scene,row['step']]=row
            else:
                assert row['anchor'] is None
            if owner is not None and row['owner_cd']>8 and 2<=row['actions'][owner]<=5 and row['native_submissions'][owner]=='accepted':
                moved=True
    assert first_rows.keys()==anchors.keys()
    for pair in pairs:
        scene,step,label=pair['scene'],pair['step'],pair['action']
        key=(scene,step,label)
        a=anchors[scene,step]
        refmeta,ref=refs[scene]
        confirm_values(a,pair['reference'],refmeta,ref)
        actions=a['legal_attacks']; target=a['target']; owner=a['owner']
        assert actions==[idx for idx,i in enumerate(a['owner_legal_mask']) if idx>=6 and i]
        assert a['alternate_action'] is None or (a['alternate_action'] in actions and a['alternate_action']!=6+target)
        avail=label!='switch' or a['alternate_action'] is not None
        assert avail==pair['available']
        if not avail:
            assert pair['candidate'] is None
            checks[key]=dict(identical_full_actions=None)
            totals['unavailable_splits']+=1
            continue
        meta,branch=trace(data/f'scene-{scene:03}'/f'step-{step:03}'/label)
        totals['native_games']+=1
        totals['native_decisions']+=len(branch)
        assert meta['verified_prefix_steps']==step-1 and meta['verified_fork_state']
        assert meta['episode']['initial_state_sha256']==refmeta['episode']['initial_state_sha256']
        assert meta['episode']['scenario_sha256']==refmeta['episode']['scenario_sha256']
        assert meta['action']==label
        for old,new in zip(ref[:step-1],branch[:step-1]):
            # Full rows are compared, including both endogenous controller memory hashes and native outcomes.
            assert old==new,(scene,step,label,old['step'])
        totals['matched_preceding_steps_within_pairs']+=step-1
        i=step-1
        arow,brow=ref[i],branch[i]
        for field in ('before_sha256','manager_before_sha256','parent_hidden_before_sha256','parent_hidden_after_sha256','masks','anchor','native_outcome_before','base_actions','phase_prior_accepted_move','phase_eligible'):
            assert arow[field]==brow[field],(key,field)
        assert all(arow['actions'][j]==brow['actions'][j] for j in range(len(arow['actions'])) if j!=owner)
        expected={'wait':1,'switch':a['alternate_action'],'handoff':a['rule_action']}[label]
        assert brow['actions'][owner]==expected and brow['execution']==label
        handrows=[r for r in branch if r['execution']=='handoff']
        if label=='handoff':
            assert handrows and all(r['step']>=step and r['invocation']==a['invocation'] and r['owner']==owner and r['owner_action']==r['owner_rule_action'] for r in handrows)
            assert len(handrows)==len([r for r in branch[i:] if r['invocation']==a['invocation']])
        else:
            assert not handrows and sum(r['execution']==label for r in branch)==1
        confirm_values(a,pair['candidate'],meta,branch)
        identical=len(ref)==len(branch) and all(l['actions']==r['actions'] for l,r in zip(ref,branch))
        if identical:
            assert meta['episode']['outcome']==refmeta['episode']['outcome'] and all(l['native_outcome_after']==r['native_outcome_after'] for l,r in zip(ref,branch))
        checks[key]=dict(identical_full_actions=identical)
        totals['same_first_action']+=arow['actions']==brow['actions']
        totals['identical_full_actions']+=identical
    return dict(split=split,scene_count=len(refs),anchors=len(anchors),source_sha256=sha(data/'pairs.jsonl'),
                counts=dict(totals),audit_script_sha256=sha(Path(__file__)),
                checks=['Independent first-eligible-in-invocation reconstruction from accepted move and legal mask.',
                        'All native pre-fork trajectory rows identical; initial digest, situation, recurrent state and rule-controller memory equal at intervention.',
                        'Local owner, target, team health and terminal labels recomputed from native trace and caps, including early terminal.',
                        'Native replay file hashes, archive summary, complete status, effective move recipients and full-action ties verified.']),checks
