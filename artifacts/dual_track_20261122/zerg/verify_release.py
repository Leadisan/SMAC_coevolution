"""Final receipt for all native result paths, opening alignment and frozen source hashes."""
import sys
sys.dont_write_bytecode=True
from collections import Counter
from audit_dual import HERE,read,sha,save
def main():
    f=read(HERE/'freeze.json')
    assert all(sha(HERE/p)==h for p,h in f['hashes'].items())
    sections={}
    all_seeds=set()
    all_scenarios=set()
    for s,rows_name,arms,per in [('test','native_rows.json',f['arms'],24),
                                ('confirmation','confirmation_rows.json',f['confirm_arms'],300)]:
        rows=read(HERE/rows_name)
        counts=Counter(r['arm'] for r in rows)
        assert set(counts)==set(arms) and set(counts.values())=={per}
        parts=set((r['seed'],r['scenario'],r['initial']) for r in rows)
        assert len(parts)==per and len({y for _,y,_ in parts})==per
        assert len({z for _,_,z in parts})==per
        assert len(set((r['seed'],r['arm']) for r in rows))==len(rows)
        for r in rows:
            d=read(HERE/r['result_path'])
            assert all(r[k]==d[k] for k in ('arm','seed','scenario','initial','outcome'))
        seeds={v[0] for v in parts}; scenarios={v[1] for v in parts}
        assert not (seeds & all_seeds or scenarios & all_scenarios)
        all_seeds.update(seeds);all_scenarios.update(scenarios)
        sections[s]=dict(results=len(rows),distinct_openings=len(parts),counts=counts,rows_sha256=sha(HERE/rows_name),audit_sha256=sha(HERE/f'audit_{s}.json'))
    reused=[]
    prior=HERE.parents[1]/'cycle_20261122/zerg'
    old=HERE.parents[1]/'races_20261121/zerg'
    paths=[HERE/'develop.json']
    for d in [prior,old]:
        paths.extend(sorted(d.glob('train*.json'))+sorted(d.glob('dev*.json'))+sorted(d.glob('qualify*.json'))+sorted(d.glob('test*.json'))+sorted(d.glob('confirm*.json'))+sorted(d.glob('refine*.json'))+sorted(d.glob('blinddev*.json')))
    safe=0
    for p in paths:
        d=read(p)
        if not isinstance(d,dict) or 'episodes' not in d or not isinstance(d['episodes'],list):continue
        ep=d['episodes']
        if not ep or not isinstance(ep[0],dict) or 'sc2_seed' not in ep[0]:continue
        safe+=1
        if all_seeds.intersection(e['sc2_seed'] for e in ep) or all_scenarios.intersection(e['sha256'] for e in ep):reused.append(str(p))
    assert not reused,reused
    save(HERE/'integrity.json',dict(splits=sections,old_manifests_checked=safe,overlap=reused,frozen_source_hashes_verified=len(f['hashes']),development_only_factorial=sha(HERE/'assignment_factorial_dev.json'),development_only_actor_ablation=sha(HERE/'dev_actor_checks.json')))
if __name__=='__main__':main()
