"""Declared seed and scenario partitions are checked without opening any formal outcomes."""
from study import *
def collect(paths):
    store={}
    for path in paths:
        if not path.exists():continue
        cfg=native.read(path);es=cfg.get('episodes')
        if not es:continue
        store[str(path)]={'seed':{e['sc2_seed'] for e in es},'manifest_hash':{e['sha256'] for e in es}}
    return store
def counts(parts):
    return {Path(k).stem:len(v['seed']) for k,v in parts.items()}
def union(items,k):
    return set().union(*(v[k] for v in items.values()))
if __name__=='__main__':
    selected=collect([native.manifest(n) for n in sys.argv[1].split(',')]);recent=collect([native.manifest(n) for n in ['learn','check','fresh']]);archive=collect([OLD/'manifests'/f'{s}.json' for s in ['D','V','X','Y']]);early=collect([native.manifest('dev')])
    datasets={'formal':selected,'exclusive_development':recent,'archive_development':archive,'earlier_within_race_pilot':early}
    overlaps={}
    from itertools import combinations
    for label,items in datasets.items():
        for k in ('seed','manifest_hash'):assert len(union(items,k))==sum(len(v[k]) for v in items.values()),label
    for (l,a),(r,b) in combinations(datasets.items(),2):
        overlaps[f'{l}/{r}']={k:len(union(a,k)&union(b,k)) for k in ['seed','manifest_hash']};assert not any(overlaps[f'{l}/{r}'].values())
    print({k:counts(v) for k,v in datasets.items()})
    native.write(HERE/'reports'/('partition_'+sys.argv[1].replace(',','_')+'.json'),dict(training_rng=[31,53,79],environment_panels={k:counts(v) for k,v in datasets.items()},overlaps=overlaps,scenario_sha_note='Native per-arm release also checks same initial state and scenario in each pair and uniqueness of 300 realized initial states. Early pilot was never passed to GLM.'))
