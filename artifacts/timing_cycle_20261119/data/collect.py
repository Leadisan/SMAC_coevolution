"""Fresh native paired development games for a one-decision timing intervention."""
from concurrent.futures import ThreadPoolExecutor, as_completed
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
NATIVE = ROOT / 'SMAC_skills/sc2_skill_adapter/.venv/bin/python'
RUNTIME = HERE.parent / 'runtime'
ADAPTER = ROOT / 'SMAC_skills/sc2_skill_adapter'
BASE_MANIFEST = ROOT / 'artifacts/route_return_v2_20261119/evaluation/development_manifest.json'
SEED = 87110000
SCENES = 128
LIBRARY = 'K1'
PREFIX_KEYS = ('before_sha256', 'masks', 'base_actions', 'timing_state_before',
               'timing_offer', 'timing_features', 'timing_choice_eligible', 'public_before')


def read(path):
    with (gzip.open if path.suffix == '.gz' else open)(path, 'rt') as file:
        return json.load(file)


def write(path, obj, lines=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(f'{path.name}.{os.getpid()}.pending')
    with (gzip.open if path.suffix == '.gz' else open)(pending, 'wt') as stream:
        if lines:
            for row in obj:
                stream.write(json.dumps(row, separators=(',', ':'), allow_nan=False)+'\n')
        else:
            json.dump(obj, stream, separators=(',', ':'), allow_nan=False)
    pending.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def init():
    sys.path.insert(0, str(ADAPTER))
    from bridge.scenarios import generate_manifest, validate_manifest
    manifest = generate_manifest(read(BASE_MANIFEST)['env_args'], SCENES, SEED)
    validate_manifest(manifest)
    assert len(set(x['sha256'] for x in manifest['episodes'])) == SCENES
    for path in (HERE.parent/'evaluation/manifests').glob('*.json'):
        keys = {x['sha256'] for x in read(path)['episodes']}
        assert all(x['sha256'] not in keys for x in manifest['episodes'])
    if (HERE/'manifest.json').exists():
        assert manifest == read(HERE/'manifest.json')
    else:
        write(HERE/'manifest.json', manifest)


def visible_summary(payload):
    s = payload['state']
    visible = {k: u['tag'] for k, u in s['visible_enemies'].items()}
    units = []
    for key, u in sorted(s['allies'].items()):
        rel = s['relations'].get(key, {})
        statuses = {v: rel.get(v, {}).get('enemy_weapon_range_status') for v in visible}
        known = all(x in ('in_range', 'out_of_range', 'no_compatible_weapon') for x in statuses.values())
        alive = bool(u['alive'])
        units.append(dict(tag=u['tag'], alive=alive, cd=u['weapon_cooldown_loops'] if alive else None,
            hp=u['effective_health']/(u['max_health']+u['max_shield']) if alive else 0.,
            position=u['position'], ranges=statuses, exposure=sum(x=='in_range' for x in statuses.values()) if alive and known else None))
    return dict(units=units, visible=visible)


def game(manifest, scene, folder, anchor=None, ref=None):
    receipt = folder/'receipt.json'; trace = folder/'trace.json.gz'; replay = folder/'episode.SC2Replay'
    if receipt.exists():
        r = read(receipt)
        assert sha(trace) == r['trace_sha256'] and sha(replay) == r['episode']['replay_sha256']
        return r, read(trace)
    sys.path.insert(0, str(RUNTIME))
    from timing_runtime import CONTRACT, TimingMatch, make_policy
    sys.path.insert(0, str(ROOT/'artifacts/route_return_v2_20261119/evaluation'))
    from evaluate import previous_helpers
    helpers = previous_helpers()
    folder.mkdir(parents=True, exist_ok=True)
    if replay.exists():
        replay.rename(folder/f'incomplete-{time.time_ns()}.SC2Replay')
    contract = read(Path(CONTRACT)) if isinstance(CONTRACT, (str, Path)) else CONTRACT
    match = TimingMatch(scene, manifest['env_args'], folder, contract, make_policy(LIBRARY, seed=172),
                        plan='injured', rng_seed=scene['sc2_seed'], force_at=anchor)
    rows = []
    try:
        if ref:
            assert match.initial_state_sha256 == ref[0]['episode']['initial_state_sha256']
        while not match.done:
            t = match.steps+1
            before = visible_summary(match.payload)
            row, _ = match.step()
            row['public_before'] = before
            row['public_after'] = visible_summary(match.payload)
            assert not row['observation_errors'] and all(m[a] for m,a in zip(row['masks'],row['actions']))
            if anchor and t <= anchor:
                source = ref[1][t-1]
                for key in PREFIX_KEYS:
                    assert key in row and source[key] == row[key], (scene['sc2_seed'], t, anchor, key, source.get(key), row.get(key))
                if t < anchor:
                    for key in ('actions','owner','target','started','option_end','timing_state_after'):
                        assert source[key] == row[key], (t, anchor, key)
                else:
                    assert row['timing_deferred'] and not row['started'] and source['started']
                    assert row['actions'] == row['base_actions'] == source['base_actions']
                    own = source['owner']
                    assert all(a == source['actions'][j] for j,a in enumerate(row['actions']) if j != own)
            rows.append(row)
        assert anchor is None or sum(bool(r['timing_deferred']) for r in rows)==1
        episode = match.finish(replay)
        archive = helpers.prior.verify_replay(replay, episode['steps'])
        assert episode['complete'] and episode['scenario_sha256']==scene['sha256'] and archive['replay_sha256']==sha(replay)
    finally:
        match.close()
    write(trace, rows)
    result = dict(episode=episode, archive=archive, trace_sha256=sha(trace), anchor=anchor,
                  matched_before=0 if anchor is None else anchor-1, policy=LIBRARY, model_seed=172)
    write(receipt, result)
    return result, rows


def anchors(rows):
    candidates = [x['step'] for x in rows if x['timing_choice_eligible'] and x['started']]
    if len(candidates)<=4:
        return candidates
    return [candidates[round(i*(len(candidates)-1)/3)] for i in range(4)]


def label(rows, result, folder, t, owner, target):
    # Owner and target are from the shared decision state even if the option subsequently returns to the rule.
    section = rows[t-1:t+3]
    first, last = section[0], section[-1]
    eid = f'e{target}'
    target_tag = first['public_before']['visible'][eid]
    local = []
    for row in section:
        pre, post = row['public_before'], row['public_after']
        u, v = pre['units'][owner], post['units'][owner]
        a = row['actions'][owner]
        same_target = (pre['visible'].get(eid)==target_tag)
        legal = bool(same_target and row['masks'][owner][6+target])
        ready = bool(u['alive'] and legal and u['cd']<=8)
        accepted = row['native_submissions'][owner]=='accepted'
        reset = bool(u['alive'] and v['alive'] and v['cd']>max(0.,u['cd']-8)+.5)
        roster = pre['visible']==post['visible']
        local.append(dict(t=row['step'],action=a,rule=row['base_actions'][owner],controller='option' if row['owner']==owner else 'rule',
            end=row['option_end'],started=row['started'],bound_pair=[row['owner'],row['target']],accepted=accepted,
            visible=same_target, target_legal=legal, ready=ready, attack_bound=a==6+target and accepted and legal,
            reset_bound=a==6+target and accepted and ready and reset,
            changed_position=bool(v['alive'] and u['position']!=v['position']),same_roster=roster,
            hp0=u['hp'],hp1=v['hp'],cd0=u['cd'],cd1=v['cd'],exposure0=u['exposure'],exposure1=v['exposure']))
    epi=result['episode']
    ref=first['public_before']['units'][owner]; end=last['public_after']['units'][owner]
    same_roster = all(x['public_before']['visible']==first['public_before']['visible'] and
                      x['public_after']['visible']==first['public_before']['visible'] for x in section)
    return dict(outcome=epi['outcome'],win=int(epi['outcome']=='win'),actions=first['actions'],actor_action=first['actions'][owner],
        rule_actions=first['base_actions'],hp0=ref['hp'],hp4=end['hp'],exposure0=ref['exposure'],exposure4=end['exposure'],
        same_roster4=same_roster,alive4=end['alive'],observed_decisions=len(section),terminal_before_four=len(section)<4,
        attack_ready_steps=[x['t'] for x in local if x['ready']],attack_reset_steps=[x['t'] for x in local if x['reset_bound']],
        team_hp4=sum(x['hp'] for x in last['public_after']['units']),local=local,
        recheck=rows[t].get('timing_recheck') if len(rows)>t else first.get('timing_recheck'),
        terminal_at_anchor=len(rows)==t,steps=epi['steps'],replay=str((folder/'episode.SC2Replay').relative_to(HERE)),
        replay_sha256=epi['replay_sha256'],trace_sha256=result['trace_sha256'])


def one(i):
    manifest=read(HERE/'manifest.json'); scene=manifest['episodes'][i-1]; seed=scene['sc2_seed']
    shard=HERE/'shards'/f'{seed}.json.gz'
    if shard.exists():
        return
    base=HERE/'games'/str(seed)
    result, rows = game(manifest,scene,base/'immediate')
    reference = result, rows
    pairs = []
    selected = anchors(rows)
    for t in selected:
        entry=rows[t-1]
        folder=base/f'delay-{t:03d}'
        delayed, ds=game(manifest,scene,folder,t,reference)
        o, target = entry['owner'], entry['target']
        now=label(rows,result,base/'immediate',t,o,target)
        later=label(ds,delayed,folder,t,o,target)
        first_diff = next((a['step'] for a,b in zip(rows[t-1:],ds[t-1:]) if a['actions']!=b['actions']),None)
        if first_diff is None:
            assert len(rows)==len(ds) and now['outcome']==later['outcome']
        delta=later['win']-now['win']
        pairs.append(dict(id=f'{seed}:{t}',seed=seed,scene=i,step=t,owner=o,target=target,
            owner_tag=entry['public_before']['units'][o]['tag'],target_tag=entry['public_before']['visible'][f'e{target}'],
            features=entry['timing_features'],before_sha256=entry['before_sha256'],state_before=entry['timing_state_before'],
            prefix_steps=t-1,masks=entry['masks'],immediate=now,delay=later,delta=delta,same_action=now['actions']==later['actions'],
            first_different_joint_step=first_diff))
    eligible=[r['step'] for r in rows if r['timing_choice_eligible'] and r['started']]
    write(shard,dict(scene=i,seed=seed,scenario_sha256=scene['sha256'],initial_state_sha256=result['episode']['initial_state_sha256'],
            steps=result['episode']['steps'],outcome=result['episode']['outcome'],eligible=eligible,selected=selected,pairs=pairs))


def gather(start=None,end=None):
    paths=sorted((HERE/'shards').glob('*.json.gz'))
    target=HERE
    if start is not None:
        paths=[HERE/'shards'/f'{SEED+i-1}.json.gz' for i in range(start,end+1)]
        target=HERE/f'scenes_{start:03d}_{end:03d}'
    records=[read(p) for p in paths]
    for path, rec in zip(paths, records):
        changed=False
        for p in rec['pairs']:
            if p['delay']['terminal_at_anchor'] and p['delay']['recheck'] is None:
                replay=HERE/p['delay']['replay']
                terminal=read(replay.with_name('trace.json.gz'))[-1]
                evidence=terminal['timing_recheck']
                assert evidence['status']=='episode_ended_before_recheck'
                p['delay']['recheck']=evidence
                changed=True
        if changed:
            write(path,rec)
    pairs=[p for rec in records for p in rec['pairs']]
    groups={str(n):[p for p in pairs if p['delta']==n] for n in (-1,0,1)}
    fields=('id','features','delta','same_action','first_different_joint_step')
    def brief(p):
        obj={k:p[k] for k in fields}
        for k in ('immediate','delay'):
            obj[k]={x:p[k][x] for x in ('actor_action','outcome','hp4','attack_reset_steps','recheck','observed_decisions')}
        return obj
    report=dict(scenes=len(records),first_seed=records[0]['seed'] if records else None,pairs=len(pairs),
        no_trigger=sum(not rec['pairs'] for rec in records),groups={k:len(v) for k,v in groups.items()},
        independent_seeds_by_delta={k:len(set(p['seed'] for p in v)) for k,v in groups.items()},
        same_joint_at_anchor=sum(p['same_action'] for p in pairs),identical_actions_all_game=sum(p['first_different_joint_step'] is None for p in pairs),
        examples={k:[brief(p) for p in v[:2]] for k,v in groups.items()})
    write(target/'pairs.jsonl',pairs,lines=True)
    write(target/'brief.json',report)
    return {k:v for k,v in report.items() if k!='examples'}


def dispatch(i):
    log=HERE/'logs'/f'{i:03d}.log'
    env=dict(os.environ, SC2PATH=str(ROOT/'StarCraftII'), OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
             PYTHONDONTWRITEBYTECODE='1')
    for retry in range(4):
        with log.open('a') as out:
            proc=subprocess.run([str(NATIVE),str(Path(__file__).resolve()),'one',str(i)],cwd=ROOT,env=env,stdout=out,stderr=subprocess.STDOUT)
        if not proc.returncode:
            return
        tail=log.read_text(errors='replace')[-3000:]
        if not any(s in tail.lower() for s in ('connection','free port','websocket','portfinder','timed out')):
            raise RuntimeError(f'{i} {tail}')
        time.sleep(1+retry)
    raise RuntimeError(f'{i} {tail}')


if __name__ == '__main__':
    cmd=sys.argv[1]
    if cmd=='init':
        init()
    elif cmd=='one':
        one(int(sys.argv[2]))
    elif cmd=='gather':
        print(gather(*(int(s) for s in sys.argv[2:])),flush=True)
    elif cmd=='batch':
        start,end,workers=map(int,sys.argv[2:])
        (HERE/'logs').mkdir(exist_ok=True)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures=[pool.submit(dispatch,i) for i in range(start,end+1)]
            for i,f in enumerate(as_completed(futures),1):
                f.result()
                if i in (1,4,8) or i%8==0:
                    print(gather(),flush=True)
            print(gather(),flush=True)
