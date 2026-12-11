"""Native paired direction outcomes on the strong P1 controller's development prefixes."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OLD = ROOT / 'artifacts/route_return_v2_20261119'
NATIVE = ROOT / 'SMAC_skills/sc2_skill_adapter/.venv/bin/python'
CONTRACT = ROOT / 'artifacts/skill_training_20261118/model/contract.json'
sys.path.insert(0, str(OLD/'evaluation'))
from evaluate import previous_helpers
helpers = previous_helpers()
sys.path.insert(0, str(OLD/'learning'))
from route_runtime import RouteMatch, RoutePolicy
from bridge.scenarios import generate_manifest, validate_manifest


def read(path):
    if path.suffix == '.gz':
        with gzip.open(path, 'rt') as f:
            return json.load(f)
    return json.loads(path.read_text())


def write(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.pending')
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(temp, 'wt') as stream:
        json.dump(record, stream, separators=(',',':'), allow_nan=False)
    temp.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_manifest():
    path = HERE/'manifest.json'
    if path.exists():return read(path)
    template = read(OLD/'evaluation/development_manifest.json')
    manifest = generate_manifest(template['env_args'], 144, 86110000)
    validate_manifest(manifest)
    write(path, manifest)
    return manifest


def previous_positions(payload):
    state = payload['state']
    def view(group):
        return {k:dict(tag=u['tag'],position=u['position']) for k,u in state[group].items()}
    return dict(game_loop=state['game_loop'],allies=view('allies'),visible_enemies=view('visible_enemies'))


class BranchPolicy(RoutePolicy):
    def __init__(self):
        super().__init__(mode='strong')
        self.forced=None

    def act(self, obs, mask, rng, deterministic):
        action, prob, hidden=super().act(obs,mask,rng,deterministic)
        if self.forced is not None:
            assert self.last['compete'] and (self.forced in self.inputs['lower'] or self.forced==1) and mask[self.forced]
            action=self.forced
        self.encoded=dict(obs=obs.tolist(),pre_h=hidden.tolist(),hidden=self.last['hidden'].tolist(),
                          base_logits=self.last['base_logits'].tolist(),mask=mask.tolist())
        return action,prob,hidden


PREFIX_KEYS=('before_sha256','manager_sha256','masks','owner','target','elapsed','invocation','base_actions',
             'phase_prior_accepted_move','parent_hidden_before_sha256','parent_hidden_after_sha256')


def rollout(manifest, config, folder, anchor=None, action=None, ref=None, prior_trace=None):
    folder.mkdir(parents=True, exist_ok=True)
    policy=BranchPolicy()
    match=RouteMatch(config,manifest['env_args'],folder,read(CONTRACT),policy,plan='injured',rng_seed=config['sc2_seed'])
    rows=[]; windows=[]; previous=None; verified=0
    try:
        while not match.done:
            step=match.steps+1
            manager=helpers.memory_key(match.manager)
            before=match.payload
            policy.forced=action if step==anchor else None
            row, _ = match.step()
            row['manager_sha256']=manager
            row['ally_hp_after']=[(u['effective_health']/(u['max_health']+u['max_shield']) if u['alive'] else 0.) for _,u in sorted(match.payload['state']['allies'].items())]
            if prior_trace is not None and anchor is None:
                source=prior_trace[step-1]
                assert all(source.get(k)==row.get(k) for k in (*PREFIX_KEYS,'actions','option_end')), (step,'old development baseline')
            if anchor is not None and step<=anchor:
                source=ref['rows'][step-1]
                assert match.initial_state_sha256==ref['episode']['initial_state_sha256']
                assert all(source.get(k)==row.get(k) for k in PREFIX_KEYS), (config['sc2_seed'],step,anchor,'controller/prefix')
                if step<anchor:
                    assert source['actions']==row['actions'] and source['option_end']==row['option_end']
                    verified+=1
                else:
                    owner=row['owner'];assert source['route_rule_choice']==row['route_rule_choice'] and row['owner_action']==action
                    assert all(a==source['actions'][i] for i,a in enumerate(row['actions']) if i!=owner)
            if anchor is None and row['trainable_competition']:
                assert row['owner_action']==row['route_rule_choice'] and row['owner_action'] in row['route_lower_moves']
                windows.append(dict(scene=config['index']+1,seed=config['sc2_seed'],scenario_sha=config['sha256'],step=step,
                    owner=row['owner'],target=row['target'],lower=row['route_lower_moves'],strong=row['owner_action'],
                    inputs=policy.inputs,payload={'state':before['state']},prev_public=previous,
                    owner_tag=before['state']['allies'][f"u{row['owner']}"]['tag'],target_tag=before['state']['visible_enemies'][f"e{row['target']}"]['tag'],
                    before_sha256=row['before_sha256'],manager_sha256=manager,hidden_before_sha256=row['parent_hidden_before_sha256'],**policy.encoded))
            previous=previous_positions(before)
            assert not row['observation_errors'] and all(mask[a] for mask,a in zip(row['masks'],row['actions']))
            rows.append(row)
        replay=folder/'episode.SC2Replay'
        episode=match.finish(replay)
        archive=helpers.prior.verify_replay(replay,episode['steps'])
        assert episode['complete'] and archive['replay_sha256']==episode['replay_sha256']
    finally:
        match.close()
    if anchor is not None:assert verified==anchor-1
    trace=folder/'trajectory.json.gz'
    write(trace, rows)
    receipt=dict(episode=episode, archive=archive, trajectory_sha256=digest(trace),anchor=anchor,action=action,matched_prefix=verified,
                 controller='frozen P1 / minimum exposure, retain range on ties', windows=windows)
    write(folder/'receipt.json.gz',receipt)
    return receipt,rows


def get_game(folder, *args, **kwargs):
    receipt=folder/'receipt.json.gz'
    if receipt.exists():
        result=read(receipt); path=folder/'trajectory.json.gz'
        assert digest(path)==result['trajectory_sha256'] and digest(folder/'episode.SC2Replay')==result['archive']['replay_sha256']
        return result,read(path)
    if (folder/'episode.SC2Replay').exists():
        orphan=folder/'incomplete'; orphan.mkdir(exist_ok=True)
        (folder/'episode.SC2Replay').rename(orphan/f'{time.time_ns()}.SC2Replay')
    return rollout(*args,folder=folder,**kwargs)


def label(rows, anchor, episode, source):
    r=rows[anchor-1]; own=r['owner']; msg=r['route']
    following=[]
    for x in rows[anchor:anchor+3]:
        if x['invocation']!=r['invocation']:break
        assert (x['owner'],x['target'])==(own,r['target'])
        following.append(x)
    known=msg['same_roster_observed_lower'] is not None
    actual=bool(known and msg['move_accepted'] and msg['displaced'] and msg['same_roster_observed_lower'])
    ready=[x for x in following if x['return_eligible']]
    sent=[x for x in ready if x['owner_action']==6+r['target'] and x['native_submissions'][own]=='accepted']
    recovered=[x['step'] for x in sent if x['bound_attack_reset']]
    hp0=r['owner_hp_before']; hp4=rows[min(len(rows),anchor+3)-1]['ally_hp_after'][own]
    return dict(known=known,actual=actual,returned=bool(recovered),joint=bool(actual and recovered),alive4=hp4>0,hp0=hp0,hp4=hp4,
        loss4=max(0.,hp0-hp4),outcome=episode['outcome'],accepted=msg['move_accepted'],displaced=msg['displaced'],
        observed_coverage=msg['same_roster_observed_exposure'],standing_coverage=msg['standing_exposure'],ready_steps=[x['step'] for x in ready],
        reset_steps=recovered,reason=([r]+following)[-1]['option_end'],same_roster=msg['same_visible_roster'],
        terminal_before_four=len(rows)<anchor+3,evidence=str(source.relative_to(HERE)),hash=digest(source/'episode.SC2Replay'))


def one(group, i):
    old = group=='previous_dev'
    manifest=read(OLD/'evaluation/development_manifest.json') if old else read(HERE/'manifest.json')
    config=manifest['episodes'][i-1]; seed=config['sc2_seed']; base=HERE/'games'/str(seed)
    out=HERE/'shards'/f'{seed}.json.gz'
    if out.exists():return
    prev=None
    if old:
        original=OLD/'evaluation/games/development/strong_172'/f'scene-{i:03d}'
        no=read(original/'completed.json')['attempt']
        with gzip.open(original/f'attempt-{no}'/'trajectory.jsonl.gz','rt') as f:prev=[json.loads(l) for l in f]
    receipt,rows=get_game(base/'reference',manifest,config,prior_trace=prev)
    ref=dict(rows=rows,episode=receipt['episode'])
    windows=receipt['windows']
    assert len(set(rows[w['step']-1]['invocation'] for w in windows))==len(windows)
    for w in windows:
        t=w['step']; by_action={}
        for a in w['lower']:
            folder=base/'reference'
            if a==w['strong']:
                res,other=receipt,rows
            else:
                folder=base/f'step-{t:03d}-action-{a}'
                res,other=get_game(folder,manifest,config,anchor=t,action=a,ref=ref)
            by_action[a]=label(other,t,res['episode'],folder)
        w['branches']=by_action
    write(out,dict(schema=1,source='new_train' if not old else 'previous_dev',scene=i,seed=seed,scenario_sha=config['sha256'],
                   initialization_sha256=receipt['episode']['initial_state_sha256'],opportunities=windows,
                   baseline_steps=len(rows),baseline_outcome=receipt['episode']['outcome'],baseline_receipt=str((base/'reference/receipt.json.gz').relative_to(HERE))))


def dispatch(job):
    group,n=job
    log=HERE/'logs';log.mkdir(exist_ok=True)
    path=log/f'{group}-{n:03d}.log'
    for retry in range(4):
        with path.open('a') as stream:
            proc=subprocess.run([str(NATIVE),str(Path(__file__).resolve()),'one',group,str(n)],cwd=ROOT,
              env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1'),
              stdout=stream,stderr=subprocess.STDOUT)
        if not proc.returncode:return
        tail=path.read_text(errors='replace')[-4300:]
        if not any(phrase in tail.lower() for phrase in ['failed to connect','websocket','portfinder','connection refused','connection reset','timed out','no free ports']):
            raise RuntimeError(f'{job}: {tail}')
        time.sleep(1+retry)
    raise RuntimeError(f'{job}: {path.read_text(errors="replace")[-1000:]}')


def main():
    op=sys.argv[1]
    if op=='init':make_manifest()
    elif op=='one':one(sys.argv[2],int(sys.argv[3]))
    elif op=='batch':
        start,end,workers=map(int,sys.argv[2:5]); jobs=[('new',j) for j in range(start,end+1)]
        if start==1:jobs=[('previous_dev',j) for j in range(1,9)]+jobs
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for _ in pool.map(dispatch,jobs):pass

if __name__=='__main__':main()
