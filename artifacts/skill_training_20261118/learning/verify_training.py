"""Replay all seeded PPO updates on saved samples and audit native owner/action binding."""
import hashlib
import json
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from policy import load_json, save_json, sha
from worker import Learner

HERE = Path(__file__).resolve().parent
def read_lines(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]

def same(left,right):
    if isinstance(left,torch.Tensor):
        return torch.equal(left,right)
    if isinstance(left,dict):
        return left.keys()==right.keys() and all(same(v,right[k]) for k,v in left.items())
    if isinstance(left,(tuple,list)):
        return len(left)==len(right) and all(same(a,b) for a,b in zip(left,right))
    return left==right

def audit_one(seed,arm,protocol):
    folder = HERE / arm / f'seed-{seed}'
    summary = load_json(folder/'summary.json')
    manifest = load_json(HERE/f'manifest-{seed}.json')
    events = read_lines(folder/'events.jsonl')
    episodes = read_lines(folder/'episodes.jsonl')
    assert len(events)==summary['env_steps']==sum(e['steps'] for e in episodes)==protocol['budget']
    assert all(e['initial_state_sha256'] and e['replay_sha256']==sha(e['replay']) and e['balance_audit']['passed']
               and e['scenario_sha256']==manifest['episodes'][i]['sha256'] for i,e in enumerate(episodes))
    assert [e['env_step'] for e in events]==list(range(1,len(events)+1))
    counts = Counter()
    for e in events:
        acts,mask = e['actions'],e['masks']
        assert len(acts)==len(mask)==5 and all(mask[i][a] for i,a in enumerate(acts))
        for i,(a,b) in enumerate(zip(acts,e['base_actions'])):
            assert a==b or i==e['owner']
        assert e['native_response_mapping']=='exact'
        counts.update(e['native_submissions'])
        counts['observation_errors']+=e['observation_errors']
    digest = {}
    for i in range(9):
        for ext in ('pt','json'):
            filename = f'checkpoints/v{i}.{ext}'
            digest[filename] = sha(folder/filename)
    observations = []
    losses = 0.
    for i in range(1,9):
        batch = folder/'batches'/f'b{i}.jsonl'
        update = load_json(folder/'batches'/f'update-{i}.json')
        rows = read_lines(batch)
        active = [e for e in events[(i-1)*256:i*256] if e['owner'] is not None]
        assert len(rows)==len(active)
        for r,e in zip(rows,active):
            assert e['env_step']==r['env_step'] and e['actions'][e['owner']]==r['action']
            assert r['mask']==e['masks'][e['owner']]
            wr,ws = (summary['weights'][k] for k in ('weight_ready','weight_safety'))
            assert (wr,ws)==(r['weight_ready'],r['weight_safety'])
            assert abs(r['reward']-e['reward_env']-wr*e['component_ready']-ws*e['component_safety'])<1e-7
            assert e['ready_opportunity']==(e['owner_cd']<=8 and bool(any(r['mask'][6:])))
            assert e['component_ready']==int(e['ready_attack_reset'])-int(e['ready_opportunity'] and e['cooldown_reset'] is False)
            assert abs(e['component_safety']+max(0.,e['owner_hp_before']-e['owner_hp_after']))<1e-7
            assert bool(r['bootstrap'])==(e['option_end'] in (None,'time_limit'))
            assert bool(r['trace'])==(e['option_end'] is None)
            counts['ready_opportunities']+=int(e['ready_opportunity'])
            counts['scorable_ready']+=int(e['scorable_ready'])
            counts['ready_resets']+=int(e['ready_attack_reset'])
            counts['bound_resets']+=int(e['bound_attack_reset'])
            counts['cooldown_moves']+=int(e['owner_cd']>8 and 2<=r['action']<=5)
            losses -= e['component_safety']
        assert sha(batch)==update['rollout_sha256']
        digest[str(batch.relative_to(folder))]=sha(batch)
        if i==1:
            learner = Learner(len(rows[0]['obs']),len(rows[0]['state']),seed)
            c0 = torch.load(folder/'checkpoints/v0.pt',map_location='cpu',weights_only=True)
            assert same(learner.actor.state_dict(),c0['actor'])
            assert same(learner.critic.state_dict(),c0['critic'])
            assert same(learner.opt.state_dict(),c0['optimizer'])
            actor0 = learner.flat_actor()
        replay = learner.update(rows)
        assert abs(replay['actor_delta_l2']-update['actor_delta_l2'])<1e-7 and replay['actor_delta_l2']>0
        ck = torch.load(folder/'checkpoints'/f'v{i}.pt',map_location='cpu',weights_only=True)
        assert same(learner.actor.state_dict(),ck['actor']) and same(learner.critic.state_dict(),ck['critic'])
        assert same(learner.opt.state_dict(),ck['optimizer'])
        assert update['parent_sha256']==digest[f'checkpoints/v{i-1}.json']
        assert update['policy_sha256']==digest[f'checkpoints/v{i}.json']
        actor = load_json(folder/'checkpoints'/f'v{i}.json')
        assert all(torch.equal(t,torch.tensor(actor['state'][k])) for k,t in ck['actor'].items())
        observations.append(len(rows))
    assert sum(observations)==summary['option_steps'] and sha(folder/'policy.json')==digest['checkpoints/v8.json']
    counts['active_steps']=sum(observations)
    return dict(arm=arm,seed=seed,env_steps=len(events),complete_games=sum(e['complete'] for e in episodes),
                partial_games=sum(not e['complete'] for e in episodes),native_counts=counts,
                option_hp_fraction_lost=losses,parameter_replay_exact=True,optimizer_replay_exact=True,
                max_collection_logprob_error=max(s['old_logp_error'] for s in summary['updates']),
                initial_to_final_actor_l2=float(torch.linalg.vector_norm(learner.flat_actor()-actor0)),
                dimensions=dict(actor=len(rows[0]['obs']),critic=len(rows[0]['state']),hidden=32,actions=11),
                sha256=digest,summary_sha256=sha(folder/'summary.json'),
                events_sha256=sha(folder/'events.jsonl'),episodes_sha256=sha(folder/'episodes.jsonl'))

def main():
    protocol = load_json(HERE/'protocol.json')
    assert all(sha(HERE/f)==v for f,v in protocol['source_sha256'].items())
    assert all(sha(HERE/f'manifest-{s}.json')==h for s,h in protocol['manifest_sha256'].items())
    root = HERE.parents[2]
    history = load_json(HERE.parent/'eval/historical_manifests.json')
    known_hashes, known_seeds = set(),set()
    for p, digest in history.items():
        assert sha(root/p)==digest, p
        for e in load_json(root/p)['episodes']:
            known_hashes.add(e['sha256'])
            known_seeds.add(e['sc2_seed'])
    for name in ('development','fresh'):
        for e in load_json(HERE.parent/'eval'/f'{name}_manifest.json')['episodes']:
            known_hashes.add(e['sha256'])
            known_seeds.add(e['sc2_seed'])
    for seed in protocol['seeds']:
        for e in load_json(HERE/f'manifest-{seed}.json')['episodes']:
            assert e['sc2_seed'] not in known_seeds and e['sha256'] not in known_hashes
            known_hashes.add(e['sha256'])
            known_seeds.add(e['sc2_seed'])
    runs,pairs=[],[]
    for seed in protocol['seeds']:
        paired = [audit_one(seed,arm,protocol) for arm in ('control','guided')]
        runs.extend(paired)
        c,g=(HERE/item['arm']/f'seed-{seed}' for item in paired)
        assert sha(c/'checkpoints/v0.json')==sha(g/'checkpoints/v0.json')
        c_init,g_init = (torch.load(f/'checkpoints/v0.pt',weights_only=True) for f in (c,g))
        assert same(c_init,g_init)
        ec,eg = [read_lines(f/'episodes.jsonl') for f in (c,g)]
        assert all(a['sc2_seed']==b['sc2_seed'] and a['initial_state_sha256']==b['initial_state_sha256']
                   for a,b in zip(ec,eg))
        c_events,g_events=[read_lines(f/'events.jsonl') for f in (c,g)]
        assert c_events[:256]==g_events[:256]
        c_final,g_final=(torch.load(f/'checkpoints/v8.pt',weights_only=True)['actor'] for f in (c,g))
        v=torch.cat([(t-g_final[k]).flatten() for k,t in c_final.items()])
        assert torch.linalg.vector_norm(v)>0
        pairs.append(dict(seed=seed,initial_states_and_optimizers_bit_identical=True,
                          first_256_native_steps_identical=True,training_scenarios_in_common=min(len(ec),len(eg)),
                          final_between_arm_actor_l2=float(torch.linalg.vector_norm(v))))
    save_json(HERE/'training_audit.json',dict(status='complete',protocol_sha256=sha(HERE/'protocol.json'),
            evidence='all 48 training updates independently replayed with exact actor/critic/Adam state; all 12288 native steps and replay file digests verified',
            historical_manifests_checked=len(history), train_eval_manifests_disjoint=True,runs=runs,pairs=pairs))

if __name__=='__main__':
    main()
