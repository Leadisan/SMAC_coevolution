"""Fail closed on partial runs, duplicate replays, stale sources or unmatched prefixes."""
from collections import Counter
from pathlib import Path
from native_groups import HERE,ROOT,HIST,read,sha,write
from fit_groups import comp
def run():
    count=Counter(); scenes={};raws=set();seen=set()
    source=read(HIST/'arms/split_muster.json')['sources']
    assert all(sha(ROOT/s)==v for s,v in source.items())
    for stage,expected in [('dev',360),('confirm',384),('relay2dev',24),('relay2fresh',96),('scale',600)]:
        rows={};local=set()
        for path in sorted((HERE/'games'/stage).glob('*/*/*/result.json')):
            r=read(path); key=(r['k'],r['idx'],r['split'],r['arm'])
            assert key not in rows and r['replay_sha']==sha(HERE/r['replay'])
            rows[key]=r
            if stage=='scale' and r['k']==5:continue
            local.add((r['replay'],r['seed']));raws.add(r['replay'])
        assert len(local)==expected,(stage,len(local),expected)
        for key,r in rows.items():
            if r['arm']=='base':continue
            if stage=='relay2dev':
                parent=HERE/'games/dev/2'/f"{r['split']}_{r['idx']:03}"/'base/result.json';a=read(parent)
            else:
                a=rows[key[:-1]+('base',)]
            comp(a,r)
        count[stage]=len(local);scenes[stage]={r['seed'] for r in rows.values()}
    assert len(raws)==sum(count.values())
    independent=['confirm','relay2fresh','scale']
    for stage in independent:
        assert not seen.intersection(scenes[stage]) and not scenes[stage].intersection(scenes['dev'])
        seen.update(scenes[stage])
    assert len(seen)==396
    skill_replays=list((HERE/'games/dev').glob('*/*/*/replay_metrics.json'))
    assert len(skill_replays)==360
    cap=read(HERE/'baseline_capability.json')
    assert len({r['seed'] for r in cap['cases']})==48
    write(HERE/'verified.json',{'all_native_games':sum(count.values()),'per_phase':count,
        'unique_independent_scenarios':len(seen),'incumbent_source_files':len(source),'both_player_development_audits':len(skill_replays),
        'all_orig_48_capability_audits':len(cap['cases']), 'replay_bytes_hash_checked':len(raws),'every_compared_pair_prefix_and_memory_equal':True,
        'final_sources':{p.name:sha(p) for p in [HERE/'group_policy.py',HERE/'guarded_relay.py',HERE/'available_skills.py',HERE/'scale_4.json',HERE/'RESULTS_ZH.md',HERE/'SKILLS_ZH.md']}})
if __name__=='__main__':run()
