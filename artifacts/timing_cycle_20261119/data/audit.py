"""Independently reconcile the development pairs with their replay/trace receipts."""
import argparse
from collections import Counter
from pathlib import Path
from collect import HERE, LIBRARY, ROOT, anchors, read, sha, write


def audit(limit):
    files=[HERE/'shards'/f'{k}.json.gz' for k in range(87110000,87110000+limit)]
    manifest=read(HERE/'manifest.json'); observed=[]; coverage=Counter(); duplicates=0
    rechecks=Counter(); verified_native=0; verified_prefix=0; same_actor=0
    for i,path in enumerate(files):
        shard=read(path); conf=manifest['episodes'][i]; assert shard['scenario_sha256']==conf['sha256']
        seed=shard['seed']; assert seed==conf['sc2_seed']
        base=HERE/'games'/str(seed)
        def verify(folder):
            receipt=read(folder/'receipt.json'); rows=read(folder/'trace.json.gz')
            assert receipt['trace_sha256']==sha(folder/'trace.json.gz')
            epi=receipt['episode']; assert epi['steps']==len(rows) and epi['complete'] and rows[-1]['terminated']
            assert receipt['archive']['replay_sha256']==epi['replay_sha256']==sha(folder/'episode.SC2Replay')
            assert epi['scenario_sha256']==conf['sha256'] and epi['initial_state_sha256']==shard['initial_state_sha256']
            assert all(not r['observation_errors'] and all(m[a] for m,a in zip(r['masks'],r['actions'])) for r in rows)
            return rows,epi
        ref,epi = verify(base/'immediate')
        verified_native+=1
        assert shard['selected']==anchors(ref) and len(shard['selected'])==len(set(shard['selected']))<=4
        assert [p['step'] for p in shard['pairs']]==shard['selected']
        for pair in shard['pairs']:
            t=pair['step']; a=ref[t-1]; owner=pair['owner']; target=pair['target']
            other,after_epi = verify(base/f'delay-{t:03d}'); b=other[t-1]
            verified_native+=1
            assert pair['features']==a['timing_features']==b['timing_features']
            assert set(ref[0]['timing_state_before'])=={'observation','manager','hidden','accepted_move','previous_actions','active','previous_public','invocations','pending','rng'}
            for j in range(t-1):
                assert ref[j]['timing_state_before']==other[j]['timing_state_before']
                assert ref[j]['timing_state_after']==other[j]['timing_state_after']
                assert ref[j]['actions']==other[j]['actions'] and ref[j]['masks']==other[j]['masks']
            verified_prefix+=t-1
            assert a['timing_state_before']==b['timing_state_before'] and a['masks']==b['masks']
            assert a['timing_offer']==b['timing_offer']==[owner,target] and a['started'] and b['timing_deferred']
            assert b['actions']==a['base_actions']==b['base_actions']
            assert all(x==a['actions'][j] for j,x in enumerate(b['actions']) if j!=owner)
            assert pair['immediate']['outcome']==epi['outcome'] and pair['delay']['outcome']==after_epi['outcome']
            assert pair['delta']==int(after_epi['outcome']=='win')-int(epi['outcome']=='win')
            original=(other[t] if len(other)>t else b)['timing_recheck']
            assert pair['delay']['recheck']==original and original['pair']==[owner,target]
            rechecks[original['status']]+=1
            coverage.update(k for k in ('same_action','identical_all') if (pair['same_action'] if k=='same_action' else pair['first_different_joint_step'] is None))
            if pair['delay']['same_roster4'] and pair['immediate']['same_roster4']:
                same_actor+=1
            observed.append(pair)
    allseed={e['sc2_seed'] for e in manifest['episodes']}; allconfig={e['sha256'] for e in manifest['episodes']}
    for q in sorted((HERE.parent/'evaluation/manifests').glob('*.json')):
        entries=read(q)['episodes']; assert not allseed.intersection(e['sc2_seed'] for e in entries)
        assert not allconfig.intersection(e['sha256'] for e in entries)
    result=dict(scenes=limit,paired_opportunities=len(observed),complete_native_games=verified_native,
                verified_matching_prefix_steps=verified_prefix,no_trigger=limit-len({p['seed'] for p in observed}),
                terminal_deltas=dict(Counter(p['delta'] for p in observed)),action_equivalence=dict(coverage),recheck=dict(rechecks),
                stable_roster_within_both_short_windows=same_actor,diagnostic='Four actions including intervention, truncated at terminal; static visible enemy weapon coverage count, not realized damage; original target indexed by identity; weapon reset requires public cooldown rise, accepted bound attack and ready opportunity.',
                artifacts=dict(manifest=sha(HERE/'manifest.json'),runtime=sha(HERE.parent/'runtime/timing_runtime.py'),
                               collector=sha(HERE/'collect.py'),checkpoint=sha(ROOT/'artifacts/direction_only_20261119/learning/round_002/revised/seed-172/policy.json')),
                protocol='Immediate P0 reference, intervene at most four uniformly indexed initiation opportunities per scene, first and last included. A deferred decision executes the five original rule orders, re-evaluates on the next public state, and then uses P0. Each scene is a cluster; shared reference episodes were run once.')
    write(HERE/f'audit-{limit}.json',result); print(result,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(); cli.add_argument('limit',type=int); audit(cli.parse_args().limit)
