"""Offline audit of training only. Recompute hashes, native trace, policy and reward checks."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

EVIDENCE = Path(__file__).resolve().parent
STUDY = EVIDENCE.parent
TRAIN = STUDY / 'learning'
ROOT = STUDY.parents[1]
ARMS = ('control', 'guided')


def load(path):
    return json.loads(path.read_text())


def lines(path):
    with path.open() as stream:
        return [json.loads(l) for l in stream]


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def json_hash(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def check(expect, context):
    if not expect:
        raise ValueError(str(context))


def flat(weights):
    return np.concatenate([v.reshape(-1) for _, v in sorted(weights.items())])


def weights(path):
    return {k: np.asarray(v, np.float32) for k, v in load(path)['state'].items()}


def distance(a, b):
    return float(np.linalg.norm((flat(a)-flat(b)).astype(np.float64)))


def tensor_weights(checkpoint, role):
    return {k: v.detach().numpy() for k,v in checkpoint[role].items()}


def outputs(params, records, replay_hidden=False):
    # A recorded initial hidden state belongs to the collection policy. For the
    # offline greedy-action comparison, unroll each model on the same histories.
    hidden = np.zeros(params['rnn.weight_hh'].shape[1], np.float32)
    actions, logps = [], []
    for r in records:
        if replay_hidden:
            hidden = np.array(r['hidden'],dtype=np.float32)
        elif r['new_segment']:
            hidden.fill(0)
        obs = np.asarray(r['obs'],dtype=np.float32)
        hidden = np.tanh(params['rnn.weight_ih']@obs + params['rnn.bias_ih'] +
                         params['rnn.weight_hh']@hidden + params['rnn.bias_hh'])
        logits = (params['head.weight']@hidden + params['head.bias']).astype(np.float64)
        logits[~np.array(r['mask'], dtype=bool)] = -np.inf
        actions.append(int(np.argmax(logits)))
        centered = logits-logits.max()
        logps.append(float(centered[r['action']] - np.log(np.exp(centered).sum())))
    return actions, np.array(logps)


def arm_audit(arm, seed, protocol, manifest, contract):
    path = TRAIN / arm / f'seed-{seed}'
    summary = load(path/'summary.json')
    episodes, events = lines(path/'episodes.jsonl'), lines(path/'events.jsonl')
    wr, ws = (0.,0.) if arm == 'control' else (contract['weight_ready'],contract['weight_safety'])
    ep_steps = defaultdict(list)
    counters = Counter()
    check(summary['status'] == 'complete' and summary['env_steps'] == len(events) == protocol['budget'],path)
    check(summary['seed'] == seed and summary['arm'] == arm and summary['protocol_sha256']==digest(TRAIN/'protocol.json'),path)
    check(summary['weights']==dict(weight_ready=wr,weight_safety=ws),path)
    active = {}
    chain = []
    for i, e in enumerate(events, 1):
        check(e['env_step']==i and e['version']==(i-1)//protocol['batch'], (path,i))
        ep = ep_steps[e['episode']]
        check(e['step']==len(ep)+1 and (not ep or e['game_loop']==ep[-1]['game_loop']+8),(path,i,'native cadence'))
        ep.append(e)
        actions, base, masks, owner = e['actions'], e['base_actions'], e['masks'], e['owner']
        check(len(actions)==len(base)==len(masks)==len(e['native_submissions'])==5,(path,i))
        check(all(m[a]==1 and len(m)==11 for m,a in zip(masks,actions)),(path,i,'illegal action'))
        check(all(a==b for j,(a,b) in enumerate(zip(actions,base)) if j!=owner),(path,i,'nonowner override'))
        counters.update({'native_'+k:v for k,v in Counter(e['native_submissions']).items()})
        check(all(q!='dead_noop' or a==0 for q,a in zip(e['native_submissions'],actions)),(path,i,'dead actor'))
        check(sum(q=='accepted' for q in e['native_submissions'])==sum(code==1 for code in e['native_response_codes']),(path,i,'ack mapping'))
        counters['response_mismatch_steps']+=int(e['native_response_mapping']!='exact')
        counters['observation_errors']+=e['observation_errors']
        counters['non_success_native_response_codes']+=sum(c!=1 for c in e['native_response_codes'])
        if owner is None: continue
        active[i]=e
        if e['started']:
            check(e['elapsed']==0 and e['eligible']==[owner,e['target']] and e['owner_cd']>8 and masks[owner][6+e['target']]==1,(path,i,'start'))
        else:
            check(len(ep)>1 and ep[-2]['owner']==owner and ep[-2]['target']==e['target'] and ep[-2]['invocation']==e['invocation'] and ep[-2]['option_end'] is None and e['elapsed']==1+ep[-2]['elapsed'],(path,i,'binding'))
        check(0<=e['elapsed']<4 and e['owner_action']==actions[owner],(path,i,'action'))
        ready = e['owner_cd']<=8 and any(masks[owner][6:])
        reset = (e['owner_cd_after']>max(0,e['owner_cd']-8)+.5) if e['owner_alive_after'] else None
        discharge = ready and actions[owner]>=6 and reset is True
        bound = discharge and actions[owner]==6+e['target']
        ready_term = int(discharge)-int(ready and reset is False)
        loss = min(1.,max(0.,e['owner_hp_before']-e['owner_hp_after']))
        check([ready,reset,discharge,bound,ready_term,-loss]==[e['ready_opportunity'],e['cooldown_reset'],e['ready_attack_reset'],e['bound_attack_reset'],e['component_ready'],e['component_safety']],(path,i,'proxy'))
        counters.update({'invocations':int(e['started']),'ready_windows':int(ready),'scorable_ready_windows':int(ready and reset is not None),
            'all_target_reset_proxies':int(discharge),'bound_target_command_with_reset':int(bound),
            'owner_hp_fraction_lost_sum':loss,'changed_primitive':int(actions[owner]!=base[owner]),
            'above_window_with_move':int(e['owner_cd']>8 and 2<=actions[owner]<=5)})
    replay_hashes = []
    for j, ep in enumerate(episodes):
        scene=manifest['episodes'][j]
        check((ep['scenario_sha256'],ep['sc2_seed'])==(scene['sha256'],scene['sc2_seed']),(path,j,'scenario'))
        steps=ep_steps[j+1]
        check(ep['steps']==len(steps) and ep['complete']==steps[-1]['terminated'] and ep['balance_audit']['passed'] and ep['invocations']==sum(e['started'] for e in steps),(path,j,'episode'))
        check(ep['complete'] or j==len(episodes)-1,(path,j,'partial game'))
        replay=Path(ep['replay'])
        check(replay.is_file() and digest(replay)==ep['replay_sha256'] and replay.stat().st_size>64,(path,j,'replay'))
        replay_hashes.append(ep['replay_sha256'])
    check(len(episodes)==summary['episodes'] and sum(ep['complete'] for ep in episodes)==summary['complete_episodes'] and len(episodes)==len(ep_steps),(path,'metadata'))
    update_count = protocol['budget']//protocol['batch']
    prior_actor = None
    initial_actor = None
    first_batch = None
    tracked_rows = []
    max_logerr = 0.
    max_hiddenerr = 0.
    carried = None
    for j in range(update_count+1):
        wpath=path/'checkpoints'/f'v{j}.json'
        ptpath=wpath.with_suffix('.pt')
        actor=weights(wpath)
        state=torch.load(ptpath,map_location='cpu',weights_only=True)
        check(state['version']==j and load(wpath)['version']==j and np.array_equal(flat(actor),flat(tensor_weights(state,'actor'))),(path,j,'weights ABI'))
        critic=tensor_weights(state,'critic')
        check(np.isfinite(flat(actor)).all() and np.isfinite(flat(critic)).all(), (path,j,'nonfinite'))
        record = dict(version=j,actor_sha256=digest(wpath),full_checkpoint_sha256=digest(ptpath))
        if j:
            check(all(int(v['step'].item())==6*j and torch.isfinite(v['exp_avg']).all().item() and torch.isfinite(v['exp_avg_sq']).all().item() for v in state['optimizer']['state'].values()) and len(state['optimizer']['state'])==len(actor)+len(critic),(path,j,'Adam state'))
            number=str(j)
            batchpath=path/'batches'/f'b{number}.jsonl'
            batch=lines(batchpath)
            update=load(path/'batches'/f'update-{number}.json')
            check(update==summary['updates'][j-1] and update['env_steps']==j*protocol['batch'] and update['option_steps']==len(batch) and update['optimizer_steps']==6 and update['seed']==seed and update['arm']==arm,(path,j,'update counters'))
            check(update['policy_sha256']==digest(wpath) and update['parent_sha256']==chain[-1]['actor_sha256'] and update['rollout_sha256']==digest(batchpath),(path,j,'update chain'))
            delta=distance(prior_actor,actor)
            check(delta>0 and np.isclose(delta,update['actor_delta_l2'],rtol=2e-5),(path,j,'actor parameter change',delta))
            _,lp=outputs(prior_actor,batch,replay_hidden=True)
            max_logerr=max(max_logerr,float(np.max(np.abs(lp-np.array([r['logp'] for r in batch])))))
            for r in batch:
                obs=np.asarray(r['obs'],np.float32); h_in=np.asarray(r['hidden'],np.float32)
                if r['new_segment']:
                    carried = np.zeros_like(h_in)
                check(carried is not None,(path,j,'uninitialized recurrent state'))
                max_hiddenerr=max(max_hiddenerr,float(np.max(np.abs(carried-h_in))))
                w=prior_actor
                carried=np.tanh(w['rnn.weight_ih']@obs+w['rnn.bias_ih']+w['rnn.weight_hh']@h_in+w['rnn.bias_hh'])
                index=r['env_step']; tracked_rows.append(index); e=active[index]
                check((j-1)*protocol['batch']<index<=j*protocol['batch'] and r['weight_ready']==wr and r['weight_safety']==ws and r['action']==e['owner_action'] and r['mask']==[bool(m) for m in e['masks'][e['owner']]] and r['new_segment']==e['started'],(path,j,'sample'))
                expect=e['reward_env']+wr*e['component_ready']+ws*e['component_safety']
                check(np.isclose(r['reward'],expect,atol=1e-8) and r['bootstrap']==int(e['option_end'] in (None,'time_limit')) and r['trace']==int(e['option_end'] is None and not e['terminated']),(path,index,'credit'))
            record.update(rollout_sha256=digest(batchpath),actor_delta_l2=delta,option_steps=len(batch))
            if j==1: first_batch=batch
        else:
            initial_actor, initial_critic=actor,critic
            check(summary['initial_policy_sha256']==record['actor_sha256'] and not state['optimizer']['state'],(path,j,'initial'))
        chain.append(record)
        prior_actor=actor
    check(tracked_rows==list(active) and len(active)==summary['option_steps'] and max_logerr<1e-4 and max_hiddenerr<1e-5,(path,'rollout coverage/logp'))
    check(summary['final_policy_sha256']==digest(path/'policy.json')==chain[-1]['actor_sha256'],(path,'final'))
    output={'arm':arm,'seed':seed,'env_steps':len(events),'option_steps':len(active),'updates':update_count,'optimizer_steps':6*update_count,'complete_games':summary['complete_episodes'],'partial_games':len(episodes)-summary['complete_episodes'],'outcomes':dict(Counter(ep['outcome'] for ep in episodes)),'max_abs_sampled_logprob_reconstruction_error':max_logerr,'max_abs_hidden_reconstruction_error':max_hiddenerr,'initial_to_final_actor_l2':distance(initial_actor,actor),'initial_to_final_critic_l2':distance(initial_critic,critic),'counts':dict(counters),'chain':chain,'events_sha256':digest(path/'events.jsonl'),'episodes_sha256':digest(path/'episodes.jsonl'),'replay_list_sha256':json_hash(replay_hashes)}
    return output, (initial_actor,initial_critic,actor,critic,first_batch,events[:protocol['batch']],episodes)


def main():
    protocol=load(TRAIN/'protocol.json'); contract=load(STUDY/'model/contract.json')
    check(digest(STUDY/'model/contract.json')==protocol['contract_sha256'] and contract['authorized'], 'contract')
    for f,h in protocol['source_sha256'].items():
        check(digest(TRAIN/f)==h,f)
    check(digest(ROOT/'artifacts/coevolution_start_v2_20261116/plans/initial.json')==protocol['baseline_plan_sha256'],'upper plan')
    seeds=protocol['seeds']; check(seeds==[171,172,173] and protocol['budget']==2048 and protocol['batch']==256,protocol)
    runs,pairs=[],[]
    seen=set()
    for seed in seeds:
        mp=TRAIN/f'manifest-{seed}.json'; manifest=load(mp)
        check(digest(mp)==protocol['manifest_sha256'][str(seed)] and json_hash({k:v for k,v in manifest.items() if k!='sha256'})==manifest['sha256'],mp)
        for row in manifest['episodes']:
            check(json_hash(row['episode_config'])==row['sha256'] and row['sha256'] not in seen and row['sc2_seed'] not in seen,(seed,row['index']))
            seen.update([row['sha256'],row['sc2_seed']])
        pair=[]
        for arm in ARMS:
            result,packet=arm_audit(arm,seed,protocol,manifest,contract); runs.append(result);pair.append(packet)
        a,b=pair
        check(distance(a[0],b[0])==distance(a[1],b[1])==0,(seed,'same initialization'))
        first_native_equal=sum(x==y for x,y in zip(a[5],b[5]))
        allowed=('obs','state','mask','action','hidden','next_state','env_step','logp','new_segment','trace','bootstrap')
        both_identical=len(a[4])==len(b[4]) and all(all(r[k]==t[k] for k in allowed) for r,t in zip(a[4],b[4]))
        # Use the control batch as the common diagnostic input even if collection differed across arms.
        basis=a[4]
        unchanged=outputs(a[0],basis)[0]; ctrl=outputs(a[2],basis)[0]; guided=outputs(b[2],basis)[0]
        pairs.append({'seed':seed,'common_played_scenario_prefix':min(len(a[6]),len(b[6])),'identical_initial_state_hash_in_common_scenarios':sum(e['initial_state_sha256']==f['initial_state_sha256'] for e,f in zip(a[6],b[6])),
            'first_batch_identical_native_rows':first_native_equal,'first_batch_actor_and_critic_inputs_actions_identical':both_identical,
            'shared_init_actor_l2':distance(a[0],b[0]),'shared_init_critic_l2':distance(a[1],b[1]),
            'control_vs_guided_final_actor_l2':distance(a[2],b[2]),'control_vs_guided_final_critic_l2':distance(a[3],b[3]),
            'offline_shared_history_greedy':{'denominator_control_first_batch_active_steps':len(basis),'control_final_differs_from_init':sum(i!=j for i,j in zip(unchanged,ctrl)),'guided_final_differs_from_init':sum(i!=j for i,j in zip(unchanged,guided)),'control_final_differs_from_guided_final':sum(i!=j for i,j in zip(ctrl,guided))}})
    totals=Counter()
    for r in runs:
        totals.update(r['counts'])
    audit={'status':'passed','scope':'six training runs only, no evaluation data or extra games. Inputs and actions come from train event rows; native responses are acknowledgements.','protocol_sha256':digest(TRAIN/'protocol.json'),'audit_script_sha256':digest(Path(__file__)),'reward_contract':{'weight_ready':contract['weight_ready'],'weight_safety':contract['weight_safety'],'control_weights':[0,0],'ready':'Eligible at cooldown <=8 and any legal attack. +1 for attack command plus owner cooldown reset, -1 for alive owner with no reset, else 0. Does not prove a hit or identify the struck target. Non-bound attack can earn +1.','safety':'Negative per-active-step HP plus shield loss fraction, lower capped at -1; no credit after handoff.','limits':'Four-step options with repeated invocations; budget fixed in environment steps, not number of active samples. Greedy comparison unrolls each checkpoint on the control first-batch observation/previous-action histories; no policy outcomes inferred. Code logs bound identities and start eligibility; type and target selection are enforced in runtime. Full raw per-step team observations are represented by a digest in new training traces.'},'total_env_steps':sum(r['env_steps'] for r in runs),'total_active_steps':sum(r['option_steps'] for r in runs),'native_total':dict(totals),'pairs':pairs,'runs':runs}
    dest=EVIDENCE/'train_audit.json'
    dest.write_text(json.dumps(audit,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    print(dest, audit['total_env_steps'],audit['total_active_steps'],totals)
    print(json.dumps(pairs,indent=2))


if __name__=='__main__':
    main()
