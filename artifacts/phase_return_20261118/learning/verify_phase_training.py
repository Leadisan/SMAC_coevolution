"""Independent reconstruction of every native gate, action distribution and frozen hidden transition."""
from collections import Counter
import gzip
import json
from pathlib import Path

import numpy as np
from mpyq import MPQArchive
from s2protocol import versions

from phase_runtime import BASE_POLICY, HERE, PhasePolicy, digest, sha
from phase_train import ARMS, BATCH, BUDGET, SEEDS, source
from policy import Policy, load_json, save_json


def read_rows(path):
    opener=gzip.open if str(path).endswith('.gz') else open
    with opener(path,'rt') as f:
        return [json.loads(l) for l in f]


def audit_arm(arm,seed):
    directory=HERE/arm/f'seed-{seed}'
    protocol=load_json(HERE/'protocol.json')
    summary=load_json(directory/'summary.json')
    assert summary['protocol_sha256']==sha(HERE/'protocol.json') and source()==protocol['source_sha256']
    assert summary['weights']==protocol['weights'][arm]
    steps=read_rows(directory/'events.jsonl.gz')
    episodes=read_rows(directory/'episodes.jsonl')
    hist=Counter()
    replay_version=versions.build(75689)
    assert len(steps)==sum(e['steps'] for e in episodes)==BUDGET
    for ep in episodes:
        replay=Path(ep['replay'])
        assert sha(replay)==ep['replay_sha256']
        arch=MPQArchive(str(replay))
        header=versions.latest().decode_replay_header(arch.header['user_data_header']['content'])
        assert header['m_elapsedGameLoops']==2+8*ep['steps'] and header['m_version']['m_baseBuild']==75689
        assert arch.read_file('replay.game.events') and next(replay_version.decode_replay_tracker_events(arch.read_file('replay.tracker.events')))
        hist['validated_replays']+=1
    current_base=Policy.load(BASE_POLICY)
    rng=np.random.default_rng(seed)
    last_key=None
    last_actions=[0]*5
    accepted_move=False
    pair_prefix=[]
    for b in range(1,len(summary['updates'])+1):
        update=summary['updates'][b-1]
        path=directory/'batches'/f'b{b}.jsonl'
        assert sha(path)==update['rollout_sha256'] and sha(directory/'checkpoints'/f'v{b}.json')==update['head_sha256']
        assert sha(directory/'checkpoints'/f'v{b-1}.json')==update['parent_head_sha256']
        records=read_rows(path)
        tokens={r['env_step']:r for r in records}
        assert len(tokens)==len(records)==update['option_steps']
        head=PhasePolicy.load(directory/'checkpoints'/f'v{b-1}.json')
        if b==1:
            assert not head.weight.any() and not head.bias.any()
        n_active=0
        for row in steps[(b-1)*BATCH:b*BATCH]:
            actions=row['actions']
            if row['step']==1:
                last_actions=[0]*5
            assert all(row['masks'][i][a] for i,a in enumerate(actions))
            if b==1:
                pair_prefix.append((row['episode'],row['before_sha256'],tuple(actions),row['phase_eligible'],
                                    row.get('parent_hidden_after_sha256'),row['native_submissions']))
            if row['owner'] is not None:
                owner=row['owner']
                key=(row['episode'],row['invocation'],owner,row['target'])
                if row['started']:
                    assert key!=last_key
                    current_base.reset()
                    accepted_move=False
                else:
                    assert key==last_key
                last_key=key
                t=tokens[row['env_step']]
                obs=np.asarray(t['obs'],np.float32)
                mask=np.asarray(row['masks'][owner],bool)
                assert np.array_equal(obs[-11:],np.eye(11)[last_actions[owner]])
                assert np.array_equal(current_base.hidden,np.asarray(t['hidden'],np.float32))
                base_action,_,pre=current_base.act(obs,mask,rng,True)
                h=current_base.hidden
                assert np.array_equal(h,np.asarray(t['parent_hidden_after'],np.float32))
                raw=current_base.w['head.weight']@h+current_base.w['head.bias']
                assert np.array_equal(raw,np.asarray(t['base_logits'],np.float32))
                assert digest(pre)==row['parent_hidden_before_sha256'] and digest(h)==row['parent_hidden_after_sha256']
                assert base_action==row['parent_owner_action'] and list(t['mask'])==mask.tolist()
                bound=6+row['target']
                assert bound==row['bound_target_action']==t['bound_action']
                assert accepted_move==row['phase_prior_accepted_move']
                eligible=accepted_move and row['owner_cd']<=8 and bool(mask[bound])
                assert eligible==t['return_eligible']==row['phase_eligible']==row['phase_used']
                assert row['owner_action']==t['action']
                logits=raw.copy()
                if eligible:
                    residual=head.weight@h+head.bias
                    logits+=residual[:11]
                    logits[bound]+=residual[11]
                    n_active+=1
                    hist['phase_sampled']+=1
                    hist['bound_chosen']+=row['owner_action']==bound
                else:
                    hist['base_argmax_verified']+=1
                masked=np.where(mask,logits,-1e9)
                probs=np.exp((masked-masked.max()).astype(np.float64))
                probs/=probs.sum()
                predicted=int(rng.choice(11,p=probs)) if eligible else base_action
                assert predicted==t['action'] and abs(np.log(probs[predicted])-t['logp'])<1e-9
                loss=row['reward_env']+.025*row['component_ready']+.01*row['component_safety']
                assert abs(loss-t['reward'])<1e-7
                assert t['trace']==int(row['option_end'] is None)
                assert t['bootstrap']==int(row['option_end'] in (None,'time_limit'))
                if row['owner_cd']>8 and 2<=predicted<=5 and row['native_submissions'][owner]=='accepted':
                    accepted_move=True
            else:
                assert row['env_step'] not in tokens and not row['phase_eligible']
            last_actions=actions
        assert n_active==update['eligible_steps']
        assert update['optimizer_steps']==(6 if n_active else 0)
    assert summary['phase_counts']['eligible']==hist['phase_sampled']
    assert summary['final_head_sha256']==sha(directory/'policy.json')==sha(directory/'checkpoints/v8.json')
    return dict(hist),pair_prefix


def main():
    result={}
    for seed in SEEDS:
        prefixes=[]
        result[str(seed)]={}
        for arm in ARMS:
            counts,prefix=audit_arm(arm,seed)
            result[str(seed)][arm]=counts
            prefixes.append(prefix)
        assert prefixes[0]==prefixes[1] and len(prefixes[0])==BATCH
        result[str(seed)]['identical_initial_paired_native_steps']=BATCH
    data=dict(status='complete',environment_steps=BUDGET*len(ARMS)*len(SEEDS),training=result,
              parent_sha256=sha(BASE_POLICY),protocol_sha256=sha(HERE/'protocol.json'),
              audit_script_sha256=sha(Path(__file__)),source_hashes_match=True,
              checks=['Native action masks/submissions, option identity and causal guard reconstructed step by step.',
                      'Original v8 hidden and logits recomputed exactly from external saved observations and executed prior actions at every active decision.',
                      'Executed argmax or learned residual sample including RNG and logp reconstructed; pair trajectories identical in every initial 512-step segment.',
                      'Original option reward, GAE traces/bootstrap and per-phase optimizer counts independently checked. Replays verified for native build and elapsed loops.'])
    save_json(HERE/'training_audit.json',data)
    print(json.dumps(data))

if __name__=='__main__':
    main()
