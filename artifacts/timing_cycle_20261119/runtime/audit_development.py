"""Cross-check development pair summaries against complete native trajectories."""
from collections import Counter
from functools import lru_cache
import gzip
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE.parent/'data'
def read(path):
    with (gzip.open if path.suffix=='.gz' else open)(path,'rt') as stream:
        return json.load(stream)

def audit():
    pairs=[]
    seeds=[]
    checks=Counter()
    categories=Counter()
    for path in sorted((DATA/'shards').glob('*.json.gz')):
        shard=read(path)
        seed=shard['seed']
        seeds.append(seed)
        folder=DATA/'games'/str(seed)
        @lru_cache(maxsize=5)
        def game(name):
            d=folder/name
            receipt=read(d/'receipt.json')
            assert receipt['episode']['complete']
            assert hashlib.sha256((d/'trace.json.gz').read_bytes()).hexdigest()==receipt['trace_sha256']
            assert hashlib.sha256((d/'episode.SC2Replay').read_bytes()).hexdigest()==receipt['episode']['replay_sha256']
            return read(d/'trace.json.gz'),receipt['episode']
        for p in shard['pairs']:
            t=p['step']-1
            rows_a,ep_a=game('immediate')
            rows_b,ep_b=game(f'delay-{t+1:03d}')
            a,b=rows_a[t],rows_b[t]
            assert ep_a['initial_state_sha256']==ep_b['initial_state_sha256']==shard['initial_state_sha256']
            assert p['delta']==int(ep_b['outcome']=='win')-int(ep_a['outcome']=='win')
            assert all(x['actions']==y['actions'] and x['timing_state_before']==y['timing_state_before']
                       and x['timing_state_after']==y['timing_state_after'] for x,y in zip(rows_a[:t],rows_b[:t]))
            assert a['timing_state_before']==b['timing_state_before']==p['state_before']
            assert a['masks']==b['masks']==p['masks'] and a['timing_features']==b['timing_features']==p['features']
            assert a['started'] and not b['started'] and b['timing_deferred']
            assert b['actions']==b['base_actions']==a['base_actions']
            owner,target=p['owner'],p['target']
            assert [owner,target]==[a['owner'],a['target']]==a['timing_offer']==b['timing_offer']
            assert len(a['actions'])==5 and all(a['actions'][i]==b['actions'][i] for i in range(5) if i!=owner)
            f=p['features']
            u=a['public_before']['units'][owner]
            assert f['cd_loops']==u['cd'] and f['ready_in_steps']==math.ceil(u['cd']/8)
            assert f['hp_ratio']==u['hp'] and u['tag']==p['owner_tag']
            assert a['public_before']['visible'][f'e{target}']==p['target_tag']
            mates=[i for i,v in enumerate(a['public_before']['units']) if i!=owner and v['alive'] and a['masks'][i][6+target]]
            assert f['ally_can_attack_target']==len(mates)
            assert f['ally_ready_on_target']==sum(a['public_before']['units'][i]['cd']<=8 for i in mates)
            for arm,rows,ep in [('immediate',rows_a,ep_a),('delay',rows_b,ep_b)]:
                saved=p[arm]
                assert saved['outcome']==ep['outcome'] and saved['win']==int(ep['outcome']=='win')
                section=rows[t:t+4]
                assert saved['hp4']==section[-1]['public_after']['units'][owner]['hp']
                reset=[]
                for q in section:
                    pre=q['public_before']['units'][owner];post=q['public_after']['units'][owner]
                    if (pre['alive'] and post['alive'] and q['masks'][owner][6+target] and q['actions'][owner]==6+target
                        and q['public_before']['visible'].get(f'e{target}')==p['target_tag']
                        and pre['cd']<=8 and post['cd']>max(0.,pre['cd']-8)+.5 and q['native_submissions'][owner]=='accepted'):
                        reset.append(q['step'])
                assert reset==saved['attack_reset_steps']
            recheck=(rows_b[t+1] if t+1<len(rows_b) else b)['timing_recheck']
            assert recheck['source_step']==t+1 and recheck['pair']==[owner,target]
            assert recheck['owner_tag']==p['owner_tag'] and recheck['target_tag']==p['target_tag']
            checks['common_prefix_decisions']+=t
            checks['paired_windows']+=1
            checks['different_first_joint']+=a['actions']!=b['actions']
            categories[recheck['status']]+=1
            pairs.append(p)
    def split(metric):
        keep=[r for r in pairs if metric(r['features'])]
        return {str(v):dict(windows=sum(x['delta']==v for x in keep), scenes=len({x['seed'] for x in keep if x['delta']==v}))
                for v in (-1,0,1)}
    stats=dict(scenes=len(seeds), scene_files=[min(seeds),max(seeds)], checks=dict(checks), rechecks=dict(categories),
               overall=split(lambda f:True), ready_teammate=split(lambda f:f['ally_ready_on_target']>=1),
               near_range_limit=split(lambda f:f['range_slack']<=1),
               repeated_local_signature=split(lambda f:(f['ready_in_steps'],f['n_lower_routes'],
                                  f['ally_ready_on_target'],f['standing_cover'])==(3,2,0,3)))
    print(json.dumps(stats,indent=2))
    return stats
if __name__=='__main__':
    audit()
