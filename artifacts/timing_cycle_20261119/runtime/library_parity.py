"""Native action equivalence of archived strong library and timing-wrapped K0."""
from pathlib import Path
import json
import sys
from timing_runtime import CONTRACT, DIRECTION, TimingMatch, make_policy, old, read
from bridge.scenarios import generate_manifest, validate_manifest

def main(output):
    root = Path(output)
    manifest = generate_manifest(read(DIRECTION/'data/manifest.json')['env_args'], 1, 90795000)
    validate_manifest(manifest)
    scenario = manifest['episodes'][0]
    runs = {}
    for name, klass, policy in [('strong',old.RouteMatch,old.RoutePolicy.strong()),
                                ('K0',TimingMatch,make_policy('K0')),
                                ('K1',TimingMatch,make_policy('K1'))]:
        folder=root/name
        folder.mkdir(parents=True)
        match=klass(scenario,manifest['env_args'],folder,read(CONTRACT),policy,
                    plan='injured',rng_seed=scenario['sc2_seed'])
        try:
            rows=[]
            while not match.done:
                row,_=match.step()
                rows.append(row)
            ep=match.finish(folder/'episode.SC2Replay')
            assert ep['complete']
            runs[name]=(rows,ep)
        finally:
            match.close()
    archived,k0,k1=(runs[n][0] for n in ('strong','K0','K1'))
    keys=('before_sha256','masks','base_actions','actions','owner','target','invocation','started',
          'option_end','parent_hidden_before_sha256','parent_hidden_after_sha256')
    assert len(archived)==len(k0)
    assert all(all(a.get(k)==b.get(k) for k in keys) for a,b in zip(archived,k0))
    first=None
    for a,b in zip(k0,k1):
        assert a['timing_state_before']==b['timing_state_before']
        assert a['base_actions']==b['base_actions']
        if a['actions']!=b['actions']:
            own=b['owner']
            assert b['direction_changed'] and a['owner']==own
            assert all(a['actions'][i]==b['actions'][i] for i in range(5) if i!=own)
            assert a['actions'][own] in b['direction_allowed'] and b['actions'][own] in b['direction_allowed']
            first=dict(step=b['step'],role=own,enemy=b['target'],old=a['actions'][own],
                       new=b['actions'][own],allowed=b['direction_allowed'])
            break
    result=dict(seed=scenario['sc2_seed'],k0_archival_parity_steps=len(k0),first_direction_difference=first,
                outcomes={name:v[1]['outcome'] for name,v in runs.items()})
    (root/'parity.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))

if __name__=='__main__':
    main(sys.argv[1])
