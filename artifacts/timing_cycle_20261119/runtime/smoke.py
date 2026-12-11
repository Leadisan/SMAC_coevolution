"""Check old policy parity, one real deferred rule frame and independent recurring calls."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import json
from timing_runtime import CONTRACT, DIRECTION, RouteMatch, TimingMatch, make_policy, read
from bridge.scenarios import generate_manifest, validate_manifest

def run(folder, scenario, args, mode, first=None):
    folder.mkdir(parents=True)
    klass = RouteMatch if mode == 'archive' else TimingMatch
    extra = {'force_at':first} if mode == 'single' else {}
    if mode == 'repeated':
        extra = dict(timing={'clauses':[{'feature':'cd_loops','op':'gt','threshold':8}]})
    m = klass(scenario,args,folder,read(CONTRACT),make_policy('K1'),plan='injured',
              rng_seed=scenario['sc2_seed'],**extra)
    try:
        records = []
        while not m.done:
            row,_ = m.step()
            records.append(row)
        episode = m.finish(folder/'episode.SC2Replay')
        assert episode['complete']
        return records,episode
    finally:
        m.close()

def main(output):
    root = Path(output)
    args = read(DIRECTION/'data/manifest.json')['env_args']
    manifest = generate_manifest(args, 1, 90795000)
    validate_manifest(manifest)
    s = manifest['episodes'][0]
    reference, r = run(root/'original',s,args,'archive')
    baseline, b = run(root/'immediate',s,args,'immediate')
    fields = ('before_sha256','masks','base_actions','actions','owner','target','invocation',
              'started','option_end','parent_hidden_before_sha256','parent_hidden_after_sha256')
    assert len(reference)==len(baseline)
    assert all(all(x.get(key)==y.get(key) for key in fields) for x,y in zip(reference,baseline))
    opportunities = [row['step'] for row in baseline if row['timing_choice_eligible']]
    assert opportunities, 'smoke needs at least one eligible skill startup'
    step = opportunities[0]
    delayed, d = run(root/'single',s,args,'single',step)
    x,y = baseline[step-1],delayed[step-1]
    assert x['timing_state_before']==y['timing_state_before'] and x['masks']==y['masks']
    assert x['timing_offer']==y['timing_offer'] and x['owner'] is not None and y['owner'] is None
    assert x['base_actions']==y['base_actions']==y['actions'] and sum(t['timing_deferred'] for t in delayed)==1
    assert all(delayed[i]['actions']==baseline[i]['actions'] for i in range(step-1))
    other = [i for i in range(5) if i != x['owner']]
    assert all(x['actions'][i]==y['actions'][i] for i in other)
    assert step<len(delayed) and delayed[step]['timing_recheck']['source_step']==step
    recurrent, rr = run(root/'recurrent',s,args,'repeated')
    steps = [t['step'] for t in recurrent if t['timing_deferred']]
    assert len(steps) >= 2 and all(j-i>1 for i,j in zip(steps,steps[1:]))
    for row in recurrent:
        if row['timing_deferred']:
            assert row['actions']==row['base_actions'] and row['owner'] is None
    assert sum(row['observation_errors'] for seq in (baseline,delayed,recurrent) for row in seq)==0
    result = dict(seed=s['sc2_seed'],scenario_sha=s['sha256'],archive_parity_steps=len(baseline),
                  opportunities=opportunities, first_anchor=step, common_prefix_actions=step-1,
                  immediate_actions=x['actions'], original_rule_actions=y['actions'],
                  deferred_target=x['timing_offer'], recheck=delayed[step]['timing_recheck'],
                  recurring_defer_steps=steps, rechecks=dict(Counter(row['timing_recheck']['status']
                    for row in recurrent if row['timing_recheck'])), outcomes=[z['outcome'] for z in (r,b,d,rr)])
    (root/'smoke.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))

if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('output')
    main(p.parse_args().output)
