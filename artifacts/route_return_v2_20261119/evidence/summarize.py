"""Report observed fork outcomes without converting incomparable endpoints to labels."""
from collections import Counter,defaultdict
from itertools import combinations
from prior import HERE, read, sha, write

def summarize():
    all_cases=[]
    counter=Counter()
    scenes=defaultdict(set)
    receipts={}
    progress=read(HERE/'anchors.json')
    for i,c in enumerate(progress):
        rows=[]
        for a in [*c['directions'],1]:
            folder=HERE/'games'/f'{i:02}'/f'action-{a}'
            result=read(folder/'result.json')
            s=result['stats']
            anchor=result['anchor']
            assert result['verified_prefix']==c['step']-1 and result['policy_after']=='injured_human_172'
            assert result['case']==c and result['episode']['complete'] and result['other_four_unchanged']
            assert sha(folder/'episode.SC2Replay')==result['replay']['replay_sha256'] and sha(folder/'trajectory.jsonl.gz')==result['trajectory_sha256']
            receipts[str(folder.relative_to(HERE))]=sha(folder/'result.json')
            if rows:
                assert original==anchor
            original=anchor
            hp=s['fixed_window_hp'][-1]
            assert len(s['fixed_window_hp'])==4 or result['episode']['steps']==hp['step']
            distance=anchor['projected_distance'].get(str(a))
            rows.append(dict(a=a,projected=s['projected'].get(str(a),s['start']), actual=s['observed'],
                safer=s['safer'] is True and a!=1, recovered=bool(s['bound_reset_steps']), can_attack=bool(s['bound_ready_steps']),
                contact_proxy=distance<=anchor['relation']['smac_attack_distance_limit'] if distance is not None else None,
                distance=round(distance,3) if distance is not None else None, exit=s['end'],hp4=round(hp['ratio'],5),
                alive4=hp['alive'],fixed_end_step=hp['step'],win=s['outcome']=='win'))
        moves=[m for m in rows if m['a']!=1]
        flags=set()
        for x,y in combinations(moves,2):
            if None in (x['actual'],y['actual']):
                flags.add('unknown_exposure_comparison')
                continue
            if x['recovered']==y['recovered']:
                flags.add('same_return_status')
                continue
            gain,other=(x,y) if x['recovered'] else (y,x)
            flags.add('return_different')
            if gain['safer'] and other['safer']:
                flags.add('both_reduce_but_return_different')
                if gain['alive4'] and other['alive4'] and gain['hp4']>=other['hp4']:
                    flags.add('both_reduce_return_diff_survive_equal_or_more_hp')
                if not gain['alive4'] and not other['alive4']:
                    flags.add('both_reduce_return_diff_both_dead_by_four')
            if gain['hp4']<other['hp4']:
                flags.add('return_with_more_hp_lost')
        for f in flags:
            counter[f]+=1;scenes[f].add(c['scene'])
        all_cases.append(dict(scene=c['scene'],step=c['step'],owner=anchor['owner'],target=anchor['target'],
            prefix=c['arm'],before=anchor['before_sha256'],hp0=s['hp0'],standing=s['start'],options=rows,features=list(sorted(flags))))
    summary=dict(scope='Only development. 10 first-route opportunities with 2+ improving predicted directions on frozen parent, plus the earlier explicitly selected D3t26 positive example. Multiple prefixes share scene seeds; no sampling probability or general performance claim.',
         continuation='Same frozen human P1 controller after only one forced legal owner action. Baseline wait is one STOP then identical continuation. All branches restore full native game by replay; four-step followup tracks same owner independently of option exit. End outcomes descriptive.',
         n_anchors=len(all_cases),n_scenes=len(set(c['scene'] for c in all_cases)),n_branches=len(receipts),
         n_moves=len(receipts)-len(all_cases),n_stop=len(all_cases),counts=dict(counter),
         scenes_by_flag={k:sorted(v) for k,v in scenes.items()},cases=all_cases)
    write(HERE/'controlled.json',summary)
    write(HERE/'receipts.json',receipts)
    print(summary['n_anchors'],summary['n_branches'],summary['counts'],summary['scenes_by_flag'])
    for c in all_cases:
        print(c['scene'],c['step'],c['features'],[(o['a'],o['actual'],o['recovered'],o['hp4'],o['win']) for o in c['options']])

if __name__=='__main__':
    summarize()
