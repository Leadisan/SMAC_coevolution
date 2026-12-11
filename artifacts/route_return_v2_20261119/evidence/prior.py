"""Validated development examples for a first model handoff. No held-out access."""
import gzip
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OLD = ROOT / 'artifacts/closed_loop_step1_20261119'
EVAL = OLD / 'evaluation'
META = ('before_sha256', 'base_actions', 'masks', 'owner', 'target', 'invocation',
        'elapsed', 'parent_hidden_before_sha256', 'parent_hidden_after_sha256', 'manager_sha256',
        'phase_prior_accepted_move', 'route_eligible')

def read(path):
    return json.loads(path.read_text())

def write(path, data):
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def load(arm, scene):
    game = EVAL/'games/development'/arm/f'scene-{scene:03}'
    receipt = read(game/'completed.json')
    folder = game/f"attempt-{receipt['attempt']}"
    assert sha(folder/'result.json') == receipt['result_sha256']
    result = read(folder/'result.json')
    trace = folder/'trajectory.jsonl.gz'
    assert result['split']=='development' and sha(trace)==result['trajectory_sha256']
    with gzip.open(trace,'rt') as f:
        return [json.loads(l) for l in f], result, str(trace.relative_to(ROOT))

def example(scene, step, arms):
    samples=[]
    for arm in arms:
        rows, result, source = load(arm,scene)
        r=rows[step-1]
        assert r['step']==step and r['route_eligible']
        if samples:
            assert [x['actions'] for x in rows[:step-1]] == prefix
            assert [x['before_sha256'] for x in rows[:step-1]] == pre
            assert all(r.get(k)==first.get(k) for k in META)
            assert all(v==first['actions'][i] for i,v in enumerate(r['actions']) if i!=r['owner'])
        else:
            prefix=[x['actions'] for x in rows[:step-1]]
            pre=[x['before_sha256'] for x in rows[:step-1]]
            first=r
        w=[x for x in rows[step-1:] if x['invocation']==r['invocation']]
        samples.append(dict(arm=arm, action=r['owner_action'], observed=r['route']['same_roster_observed_exposure'],
                    hp_at_start=r['owner_hp_before'], hp_at_exit=w[-1]['owner_hp_after'],
                    legal_bound_steps=[x['step'] for x in w[1:] if x['masks'][r['owner']][6+r['target']]],
                    bound_reset_steps=[x['step'] for x in w[1:] if x['return_eligible'] and x['bound_attack_reset']],
                    end=w[-1]['option_end'], source=source))
    assert len(set(x['action'] for x in samples))>1
    return dict(scene=scene,step=step,owner=first['owner'],target=first['target'],start=first['route']['standing_exposure'],
                projected=first['route']['projected_exposure'],branches=samples)

if __name__=='__main__':
    anchors=read(OLD/'evidence/development_common_state_choices.json')['opportunity_choices']
    cases=[dict(scene=a['scene'],step=a['step'],arm='injured_parent_172',directions=a['lower']) for a in anchors if len(a['lower'])>=2]
    assert len(cases)==10
    cases.append(dict(scene=3,step=26,arm='injured_human_172',directions=[3,4]))
    write(HERE/'anchors.json',cases)
    old=dict(split='previous development only',scope='Original logged trajectories verified up to the first different owner action, including masks, recurrent memory, manager, joint prefix. Post-fork controller differs across logged arms. New controlled one-action replays in progress.',
         paired=[example(3,26,['injured_human_172','injured_revised_172']),example(1,37,['injured_parent_172','injured_control_173'])],
         cases_for_replay=len(cases))
    write(HERE/'brief.json',old)
