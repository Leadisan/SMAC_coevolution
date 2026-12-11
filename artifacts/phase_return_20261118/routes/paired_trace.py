"""Locate trajectory examples at the first native divergence from the frozen P1 parent."""
import argparse
import gzip
import json
from pathlib import Path

from summarize import EVAL, HERE, digest, read


def load(split, arm, scene):
    trial=EVAL/'games'/split/arm/f'scene-{scene:03d}'
    receipt=read(trial/'completed.json')
    attempt=trial/f"attempt-{receipt['attempt']}"
    result=read(attempt/'result.json')
    assert digest(attempt/'result.json')==receipt['result_sha256']
    assert digest(attempt/'trajectory.jsonl.gz')==result['trajectory_sha256']
    with gzip.open(attempt/'trajectory.jsonl.gz','rt') as f:
        rows=[json.loads(line) for line in f]
    return result,rows


def compare(split,arm,scene):
    base,original=load(split,'injured_parent_172',scene)
    candidate,revised=load(split,arm,scene)
    assert base['scenario_sha256']==candidate['scenario_sha256']
    assert base['initial_state_sha256']==candidate['initial_state_sha256']
    for old,new in zip(original,revised):
        keys=('step','before_sha256','parent_owner_action','base_actions','masks','target','owner',
              'parent_hidden_before_sha256','parent_hidden_after_sha256','invocation','phase_eligible')
        assert all(old.get(k)==new.get(k) for k in keys)
        if old['actions']==new['actions']:
            continue
        assert new['phase_used'] and old['phase_eligible'] and old['parent_owner_action']==old['owner_action']
        window=[r for r in revised[:new['step']-1] if r['invocation']==new['invocation'] and
                r['route'] and r['route']['move_accepted']]
        assert window
        move=window[0]
        same_scene={'step':new['step'],'owner':new['owner'],'target':new['target'],
                    'state':new['before_sha256'],'hidden':new['parent_hidden_before_sha256'],
                    'bound_action_id':6+new['target'],'weapon_cooldown':new['owner_cd']}
        def post_result(row):
            return {k:row[k] for k in ('owner_action','owner_cd_after','cooldown_reset','bound_attack_reset','option_end')}
        return dict(scene=scene,arm=arm,outcome_parent=base['episode']['outcome'],
                    outcome_candidate=candidate['episode']['outcome'],
                    earlier_identical_move=dict(step=move['step'],action=move['owner_action'],
                                                owner_cd=move['owner_cd'],route=move['route']),
                    first_divergence=same_scene,parent_action=post_result(old),candidate_action=post_result(new))
    assert len(original)==len(revised) and base['episode']['outcome']==candidate['episode']['outcome']
    return None


def summarize(split):
    n=len(read(EVAL/f'{split}_manifest.json')['episodes'])
    results={}
    for seed in (171,172,173):
        arm=f'injured_revised_{seed}'
        records=[compare(split,arm,i) for i in range(1,n+1)]
        results[arm]=dict(first_divergence=[r for r in records if r],identical=sum(r is None for r in records))
    return results


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('split',choices=('development','fresh'))
    args=cli.parse_args()
    if args.split=='fresh':
        assert read(HERE.parent/'model/deploy/frozen.json')['status']=='frozen'
    (HERE/f'{args.split}_paired_traces.json').write_text(json.dumps(summarize(args.split),indent=2)+'\n')
