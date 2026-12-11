"""Recompute action sets, compare each branch to its saved prefix, and verify native archive hashes."""
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
from summary import summary

HERE=Path(__file__).resolve().parent
OLD=HERE.parents[2]/'artifacts/route_return_v2_20261119'

def read(path):
    if path.suffix=='.gz':
        with gzip.open(path,'rt') as stream:return json.load(stream)
    return json.loads(path.read_text())

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit():
    expected={e['sc2_seed']:e['sha256'] for manifest in (HERE/'manifest.json',OLD/'evaluation/development_manifest.json') for e in read(manifest)['episodes']}
    assert len(expected)==152
    files=sorted((HERE/'shards').glob('*.json.gz'));assert len(files)==len(expected)
    games=Counter(); perfile={}
    for file in files:
        shard=read(file);seed=shard['seed'];assert expected[seed]==shard['scenario_sha']
        baseline=read(HERE/shard['baseline_receipt']); refpath=(HERE/shard['baseline_receipt']).parent
        ref=read(refpath/'trajectory.json.gz'); assert len(ref)==shard['baseline_steps']
        assert baseline['episode']['replay_sha256']==sha(refpath/'episode.SC2Replay') and baseline['trajectory_sha256']==sha(refpath/'trajectory.json.gz')
        targets=[x['step'] for x in ref if x['trainable_competition']];assert targets==[w['step'] for w in shard['opportunities']]
        perfile[file.name]=sha(file);games['reference_games']+=1;games['steps']+=len(ref)
        for w in shard['opportunities']:
            t=w['step'];initial=ref[t-1];assert initial['before_sha256']==w['before_sha256']
            assert initial['manager_sha256']==w['manager_sha256'] and initial['parent_hidden_before_sha256']==w['hidden_before_sha256']
            assert w['strong'] in w['lower'] and set(w['lower'])==set(map(int,w['branches']))==set(initial['route_lower_moves'])
            hashes=[w[k] for k in ('manager_sha256','before_sha256','hidden_before_sha256')];assert all(len(h)==64 for h in hashes)
            assert len(w['lower'])>=2 and w['payload']['state']['game_loop']==initial['game_loop']
            assert w['prev_public'] is None if t==1 else w['prev_public']['game_loop']+8==initial['game_loop']
            for act,z in w['branches'].items():
                a=int(act); path=HERE/z['evidence']; m=read(path/'receipt.json.gz')
                assert m['archive']['replay_sha256']==z['hash']==sha(path/'episode.SC2Replay')
                assert m['trajectory_sha256']==sha(path/'trajectory.json.gz')
                assert m['episode']['complete'] and m['episode']['sc2_seed']==seed
                assert m['archive']['game_loops']==2+8*m['episode']['steps'] and m['archive']['tracker_events']>0
                if a!=w['strong']:
                    rows=read(path/'trajectory.json.gz');games['fork_games']+=1;games['steps']+=len(rows)
                    assert m['matched_prefix']==t-1 and m['action']==a and m['anchor']==t
                    for key in ('before_sha256','manager_sha256','masks','parent_hidden_before_sha256','parent_hidden_after_sha256','owner','target','invocation','base_actions'):
                        assert [x.get(key) for x in ref[:t]]==[x.get(key) for x in rows[:t]]
                    assert [x['actions'] for x in ref[:t-1]]==[x['actions'] for x in rows[:t-1]]
                    assert all(x==ref[t-1]['actions'][i] for i,x in enumerate(rows[t-1]['actions']) if i!=w['owner'])
                    games['verified_prefix_steps']+=t-1
                else:rows=ref
                r=rows[t-1];assert r['actions'][w['owner']]==a and r['masks'][w['owner']][a]
                actual=r['route']['move_accepted'] and r['route']['displaced'] is True and r['route']['same_roster_observed_lower'] is True
                later=[x for x in rows[t:t+3] if x['invocation']==r['invocation'] and x['owner']==w['owner'] and x['target']==w['target']]
                explicit=any(x['return_eligible'] and x['owner_action']==6+w['target'] and x['native_submissions'][w['owner']]=='accepted' and x['bound_attack_reset'] for x in later)
                assert z['actual']==actual and z['returned']==explicit and z['joint']==(actual and explicit)
                assert z['hp4']==rows[min(t+3,len(rows))-1]['ally_hp_after'][w['owner']]
                assert z['alive4']==(z['hp4']>0)
                assert z['outcome']==m['episode']['outcome'];games['direction_labels']+=1
    stats=summary()
    assert stats['counts']['n_directions']==games['direction_labels'] and stats['counts']['forks']==games['fork_games']
    result=dict(status='complete',manifest_sha256=sha(HERE/'manifest.json'),collector_sha256=sha(HERE/'collect.py'), audited=dict(games),summary=stats,shard_sha256=perfile)
    with (HERE/'audit.json').open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
    print(dict(games),stats['counts'])

if __name__=='__main__':audit()
