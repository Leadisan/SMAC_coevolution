"""Follow the same bound Stalker from its first in-option cooling move to legal readiness."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
from native_playback import EVAL, HERE, SOURCE, read, sha


def entries(path):
    with gzip.open(path,'rt') as stream:
        return [json.loads(l) for l in stream]


def kind(action):
    if action==0: return 'noop'
    if action==1: return 'stop'
    if action<=5: return 'move'
    return 'attack'


def event(r,o,j,bound,inv):
    u,v = o['before'][j],o['after'][j]
    assert u['tag']==v['tag']
    masks = r['masks'][j]
    legal_targets = [i for i,a in enumerate(masks[6:]) if a]
    same_inv = r['invocation']==inv
    if same_inv:
        assert r['owner']==j
        phase='original_option'
    elif r['owner']==j:
        phase='new_option_same_owner'
    elif r['owner'] is not None:
        phase='baseline_during_other_owner_option'
    else:
        phase='baseline_no_option'
    action=r['actions'][j]
    reset=v['cd']>max(0.,u['cd']-8)+.5 if v['alive'] else None
    return dict(step=r['step'],game_loop=r['game_loop'],original_owner=j,tag=u['tag'],cd=u['cd'],
                cd_after=v['cd'],alive=u['alive'],alive_after=v['alive'],legal_targets=legal_targets,
                bound_target_legal=bound in legal_targets,bound_target=bound,actual=action,proposed_baseline=r['base_actions'][j],
                kind=kind(action),is_bound_attack=action==bound+6,reset=reset,submission=r['native_submissions'][j],
                position=u['pos'],position_after=v['pos'],phase=phase,controlling_invocation=r['invocation'],
                current_owner=r['owner'],current_target=r['target'],option_end=r['option_end'])


def first_ready(log,start,limit):
    samples_before=0
    for e in log[start:]:
        if not e['alive']:
            return {'censor':'owner_died','ready_without_legal_earlier':samples_before}
        if e['cd']<=limit:
            if e['legal_targets']:
                return {'event':e,'ready_without_legal_earlier':samples_before}
            samples_before+=1
        if not e['alive_after']:
            return {'censor':'owner_died','ready_without_legal_earlier':samples_before}
    return {'censor':'end_of_recorded_interval','ready_without_legal_earlier':samples_before}


def diagnose(arm,scene):
    src = SOURCE/arm/scene
    orig = src/f"attempt-{read(src/'completed.json')['attempt']}"
    matched=[p for p in sorted((HERE/'playback'/arm/scene).glob('attempt-*')) if (p/'verified.json').exists()
             and (p/'exit.json').exists() and read(p/'exit.json')['code']==0]
    if not matched: return None
    native=matched[-1]
    v=read(native/'verified.json')
    assert sha(orig/'trajectory.jsonl.gz') == v['source_trajectory_sha256']
    assert sha(native/'observations.jsonl.gz') == v['observations_sha256']
    rows=entries(orig/'trajectory.jsonl.gz')
    obs=entries(native/'observations.jsonl.gz')
    assert len(rows)==len(obs)==v['steps']
    indices=defaultdict(list)
    for i,(r,o) in enumerate(zip(rows,obs)):
        assert o['step']==r['step']==i+1 and r['before_sha256']==o['before_sha256']
        if r['owner'] is not None:
            indices[r['invocation']].append(i)
    windows=[]
    for inv,active in indices.items():
        j=rows[active[0]]['owner']
        b=rows[active[0]]['target']
        first=next((i for i in active if rows[i]['owner_cd']>8 and kind(rows[i]['owner_action'])=='move'),None)
        if first is None: continue
        log=[event(r,o,j,b,inv) for r,o in zip(rows,obs)]
        end=active[-1]
        assert all(e['tag']==log[first]['tag'] for e in log[first:])
        assert all(e['submission']=='accepted' for e in log[first:] if e['alive'])
        timing={}
        for threshold,label in ((8,'within_eight'),(0,'sampled_zero')):
            within=first_ready(log[:end+1],first+1,threshold)
            if 'censor' in within and within['censor']=='end_of_recorded_interval':
                within['censor']='option_ended_before_ready_decision'
            after=first_ready(log,end+1,threshold)
            any_time=first_ready(log,first+1,threshold)
            for found in (any_time,after):
                if found.get('censor')=='end_of_recorded_interval':
                    found['censor']='owner_died' if not log[-1]['alive_after'] else 'game_ended'
            timing[label]={'first':any_time,'within':within,'after_exit':after}
        windows.append(dict(arm=arm,scene=scene,invocation=inv,owner=j,target=b,
                    move=log[first],exit=log[end],reason=rows[end]['option_end'],
                    decisions_after_move_in_option=log[first+1:end+1],timing=timing))
    return v,len(indices),windows


def tally(windows,threshold,scope):
    phases=defaultdict(Counter); cens=Counter();resets=defaultdict(Counter);baseline=Counter()
    for w in windows:
        f=w['timing'][threshold][scope]
        if 'censor' in f:
            cens[f['censor']]+=1
            continue
        e=f['event']
        ph=e['phase']
        phases[ph][e['kind']]+=1
        resets[ph+':'+e['kind']][str(e['reset'])]+=1
        if ph=='original_option':
            baseline[f"{e['kind']}_vs_{kind(e['proposed_baseline'])}"]+=1
    return {'phases':dict(phases),'censored':dict(cens),'native_reset_by_action_and_phase':dict(resets),
            'in_option_action_vs_same_state_rule':dict(baseline)}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--partial',action='store_true')
    args=ap.parse_args()
    games=[]; windows=[]; all_inv=Counter()
    for src in sorted(SOURCE.glob('*/*')):
        result=diagnose(src.parent.name,src.name)
        if not result:
            if args.partial: continue
            raise RuntimeError('Missing verified playback '+str(src))
        v,n,episodes=result
        games.append(v)
        all_inv[v['arm']]+=n
        windows.extend(episodes)
    labels=sorted({w['arm'].rsplit('_',1)[0] for w in windows})
    groups={l:[w for w in windows if w['arm'].rsplit('_',1)[0]==l] for l in labels}
    groups.update({arm:[w for w in windows if w['arm']==arm] for arm in all_inv})
    summary={}
    for l,items in groups.items():
        include={g['arm'] for g in games if g['arm']==l or g['arm'].rsplit('_',1)[0]==l}
        countgames=sum(g['arm'] in include for g in games)
        summary[l]=dict(games=countgames,invocations=sum(all_inv[a] for a in include),moved_invocations=len(items),
            changed_position_during_first_move=sum(w['move']['position']!=w['move']['position_after'] for w in items),
            exit_reasons=Counter(w['reason'] for w in items),
            timing={t:{s:tally(items,t,s) for s in ('within','first','after_exit')} for t in ('within_eight','sampled_zero')})
    packet={'development_games':len(games),'native_decisions_verified':sum(g['steps'] for g in games),
            'development_manifest_sha256':sha(EVAL/'development_manifest.json'),
            'source_hashes':{p.name:sha(p) for p in [HERE/'analyze.py',HERE/'native_playback.py']},'groups':summary}
    if args.partial:
        print(json.dumps(packet))
        return
    assert len(games)==104
    for name,data in [('summary.json',packet),('verified_games.json',games)]:
        (HERE/name).write_text(json.dumps(data,indent=2)+'\n')
    with gzip.open(HERE/'invocations.jsonl.gz','wt') as f:
        for w in windows:
            f.write(json.dumps(w,separators=(',',':'))+'\n')
    print('games',len(games),'windows',len(windows))


if __name__=='__main__':
    main()
