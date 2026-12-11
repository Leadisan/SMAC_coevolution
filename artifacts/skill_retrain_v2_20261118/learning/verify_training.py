"""Replay all seeded PPO updates on saved samples and audit native owner/action binding."""
import importlib.util
import json
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from policy import load_json, save_json, sha
from worker import Learner

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREVIOUS = ROOT/'artifacts/skill_training_20261118/learning'
spec = importlib.util.spec_from_file_location('previous_worker',PREVIOUS/'worker.py')
previous_worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(previous_worker)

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
    eligible_steps = {}
    moves = {}
    eligible_actions = Counter()
    for e in events:
        if e['owner'] is not None:
            key = (e['episode'],e['invocation'],e['owner'],e['target'])
            assert (key not in moves)==e['started']
            prev = moves.get(key,False)
            bound = 6+e['target']
            eligible = prev and e['owner_cd']<=8 and bool(e['masks'][e['owner']][bound])
            assert e['return_eligible']==eligible and e['prior_cooldown_move']==prev
            eligible_steps[e['env_step']] = eligible
            if eligible:
                act = e['owner_action']
                label = 'bound' if act==bound else 'other_attack' if act>=6 else 'move' if 2<=act<=5 else 'stop'
                eligible_actions[label]+=1
            moves[key] = prev or (e['owner_cd']>8 and 2<=e['owner_action']<=5)
        acts,mask = e['actions'],e['masks']
        assert len(acts)==len(mask)==5 and all(mask[i][a] for i,a in enumerate(acts))
        for i,(a,b) in enumerate(zip(acts,e['base_actions'])):
            assert a==b or i==e['owner']
        assert e['native_response_mapping']=='exact'
        counts.update(e['native_submissions'])
        counts['observation_errors']+=e['observation_errors']
    digest = {}
    for i in range(8,17):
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
        coefficient = protocol['coefficients'][arm]
        assert coefficient==summary['auxiliary_coefficient']==update['auxiliary_coefficient']
        assert sum(eligible_steps[e['env_step']] for e in active)==update['eligible_steps']
        assert update['version']==i+8 and update['optimizer_steps']==6
        for r,e in zip(rows,active):
            assert r['return_eligible']==eligible_steps[e['env_step']] and r['bound_action']==6+e['target']
            assert e['version']==i+7 and bool(r['new_segment'])==e['started']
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
            parent = PREVIOUS/'guided'/f'seed-{seed}'/'checkpoints/v8.pt'
            assert sha(parent)==sha(folder/'checkpoints/v8.pt')==summary['initial_checkpoint_sha256']==protocol['init_sha256'][str(seed)]['pt']
            assert sha(parent.with_suffix('.json'))==sha(folder/'checkpoints/v8.json')==summary['initial_policy_sha256']==protocol['init_sha256'][str(seed)]['json']
            c0 = torch.load(parent,map_location='cpu',weights_only=True)
            learner.resume(parent)
            if arm=='control':
                reference = previous_worker.Learner(len(rows[0]['obs']),len(rows[0]['state']),seed)
                reference.actor.load_state_dict(c0['actor'])
                reference.critic.load_state_dict(c0['critic'])
                reference.opt.load_state_dict(torch.load(parent,map_location='cpu',weights_only=True)['optimizer'])
                reference.version=8
            assert same(learner.actor.state_dict(),c0['actor'])
            assert same(learner.critic.state_dict(),c0['critic'])
            assert same(learner.opt.state_dict(),c0['optimizer'])
            actor0 = learner.flat_actor()
        replay = learner.update(rows,coefficient)
        if arm=='control':
            reference.update(rows)
            assert same(reference.actor.state_dict(),learner.actor.state_dict())
            assert same(reference.critic.state_dict(),learner.critic.state_dict())
            assert same(reference.opt.state_dict(),learner.opt.state_dict())
        for metric in ('eligible_steps','eligible_bound_chosen','auxiliary_loss_mean','mean_loss'):
            assert replay[metric]==update[metric]
        assert abs(replay['actor_delta_l2']-update['actor_delta_l2'])<1e-7 and replay['actor_delta_l2']>0
        ck = torch.load(folder/'checkpoints'/f'v{i+8}.pt',map_location='cpu',weights_only=True)
        assert same(learner.actor.state_dict(),ck['actor']) and same(learner.critic.state_dict(),ck['critic'])
        assert same(learner.opt.state_dict(),ck['optimizer'])
        assert {int(v['step']) for v in ck['optimizer']['state'].values()}=={48+6*i}
        assert update['parent_sha256']==digest[f'checkpoints/v{i+7}.json']
        assert update['policy_sha256']==digest[f'checkpoints/v{i+8}.json']
        actor = load_json(folder/'checkpoints'/f'v{i+8}.json')
        assert all(torch.equal(t,torch.tensor(actor['state'][k])) for k,t in ck['actor'].items())
        observations.append(len(rows))
    assert sum(observations)==summary['option_steps'] and sha(folder/'policy.json')==digest['checkpoints/v16.json']
    counts['active_steps']=sum(observations)
    assert counts.get('rejected',0)==0 and counts['observation_errors']==0
    assert sum(eligible_actions.values())==sum(u['eligible_steps'] for u in summary['updates'])
    assert eligible_actions['bound']==sum(u['eligible_bound_chosen'] for u in summary['updates'])
    assert protocol['contract_sha256']==sha(HERE.parent/'model/contract.json')
    assert summary['protocol_sha256']==sha(HERE/'protocol.json') and summary['status']=='complete'
    return dict(arm=arm,seed=seed,env_steps=len(events),complete_games=sum(e['complete'] for e in episodes),
                partial_games=sum(not e['complete'] for e in episodes),native_counts=counts,
                aux_eligible_steps=sum(eligible_actions.values()),observed_eligible_actions=eligible_actions,
                branch_coefficient=coefficient,prior_optimizer_steps=48,final_optimizer_steps=96,
                legacy_ppo_replay_bit_exact=(True if arm=='control' else None),
                v16_policy_sha256=sha(folder/'policy.json'),final_checkpoint_sha256=sha(folder/'checkpoints/v16.pt'),
                option_hp_fraction_lost=losses,parameter_replay_exact=True,optimizer_replay_exact=True,
                max_collection_logprob_error=max(s['old_logp_error'] for s in summary['updates']),
                initial_to_final_actor_l2=float(torch.linalg.vector_norm(learner.flat_actor()-actor0)),
                dimensions=dict(actor=len(rows[0]['obs']),critic=len(rows[0]['state']),hidden=32,actions=11),
                sha256=digest,summary_sha256=sha(folder/'summary.json'),
                events_sha256=sha(folder/'events.jsonl'),episodes_sha256=sha(folder/'episodes.jsonl'))


def score_first_batch_on_fixed_histories(rows, policy_path):
    from policy import Policy
    policy = Policy.load(policy_path)
    totals = {name:Counter() for name in ('eligible','other_active')}
    for r in rows:
        if r['new_segment']:
            policy.reset()
        obs = np.asarray(r['obs'],np.float32)
        mask = np.asarray(r['mask'],bool)
        action, _, _ = policy.act(obs,mask,None,True)
        w = policy.w
        logits = (w['head.weight']@policy.hidden+w['head.bias'])[mask].astype(np.float64)
        probs = np.exp(logits-logits.max())
        probs /= probs.sum()
        target = r['bound_action']
        c = totals['eligible' if r['return_eligible'] else 'other_active']
        c['n']+=1
        c['argmax_bound']+=int(action==target)
        c['entropy_sum']-=float(np.sum(probs*np.log(probs)))
        if mask[target]:
            c['bound_legal']+=1
            c['legal_target_probability_sum']+=float(probs[np.flatnonzero(np.flatnonzero(mask)==target)[0]])
    return {name:{'n':v['n'],'argmax_bound':v['argmax_bound'],'bound_legal':v['bound_legal'],
                  'legal_bound_probability_mean':v['legal_target_probability_sum']/v['bound_legal'],
                  'entropy_mean':v['entropy_sum']/v['n']} for name,v in totals.items()}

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
        paired = [audit_one(seed,arm,protocol) for arm in ('control','revised')]
        runs.extend(paired)
        c,g=(HERE/item['arm']/f'seed-{seed}' for item in paired)
        assert sha(c/'checkpoints/v8.json')==sha(g/'checkpoints/v8.json')
        c_init,g_init = (torch.load(f/'checkpoints/v8.pt',weights_only=True) for f in (c,g))
        assert same(c_init,g_init)
        ec,eg = [read_lines(f/'episodes.jsonl') for f in (c,g)]
        assert all(a['sc2_seed']==b['sc2_seed'] and a['initial_state_sha256']==b['initial_state_sha256']
                   for a,b in zip(ec,eg))
        c_events,g_events=[read_lines(f/'events.jsonl') for f in (c,g)]
        assert c_events[:256]==g_events[:256]
        assert sha(c/'batches/b1.jsonl')==sha(g/'batches/b1.jsonl')
        c_final,g_final=(torch.load(f/'checkpoints/v16.pt',weights_only=True)['actor'] for f in (c,g))
        v=torch.cat([(t-g_final[k]).flatten() for k,t in c_final.items()])
        assert torch.linalg.vector_norm(v)>0
        first = read_lines(c/'batches/b1.jsonl')
        assert first[0]['new_segment']
        fixed = {label: score_first_batch_on_fixed_histories(first,path) for label,path in 
                 [('initial',c/'checkpoints/v8.json'),('control',c/'policy.json'),('revised',g/'policy.json')]}
        pairs.append(dict(seed=seed,same_first_training_batch_fixed_histories=fixed,initial_states_and_optimizers_bit_identical=True,
                          first_256_native_steps_identical=True,training_scenarios_in_common=min(len(ec),len(eg)),
                          final_between_arm_actor_l2=float(torch.linalg.vector_norm(v))))
    assert sha(HERE/'policy.py')==sha(PREVIOUS/'policy.py') and sha(HERE/'runtime.py')==sha(PREVIOUS/'runtime.py')
    save_json(HERE/'training_audit.json',dict(status='complete',protocol_sha256=sha(HERE/'protocol.json'),
            evidence='all 48 training updates independently replayed with exact actor/critic/Adam state; all 12288 native steps and replay file digests verified',
            historical_manifests_checked=len(history), train_eval_manifests_disjoint=True,runs=runs,pairs=pairs))

if __name__=='__main__':
    main()
