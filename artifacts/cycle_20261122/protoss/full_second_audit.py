"""Once three second-panel arms have terminal receipts, publish direct P2-P1 and cross-panel partition checks."""
from previous_reference import *
from partition_audit import collect,union
if __name__=='__main__':
 for panel in MAP:
    assert native.read(HERE/f'freeze_{panel}.json')['arm']=='cost_team'
 while not all((native.home(s,a,i)/'completion.json').exists() for h,r in MAP.items() for s,a in [(h,BASE),(h,'cost_team'),(r,'protected_quorum')] for i in range(1,101)):time.sleep(10)
 release()
 subsets={'first_formal':collect([native.manifest(s) for s in 'ABC']),'second_formal':collect([native.manifest(s) for s in MAP]),'new_develop':collect([native.manifest(s) for s in ('learn','check','fresh','check2')]),'archive':collect([OLD/'manifests'/f'{s}.json' for s in ('D','V','X','Y')]),'old_pilot':collect([native.manifest('dev')])}
 from itertools import combinations
 overlap={}
 for (a,x),(b,y) in combinations(subsets.items(),2):
    vals={k:len(union(x,k)&union(y,k)) for k in ('seed','manifest_hash')};assert not any(vals.values());overlap[a+'/'+b]=vals
 actual=[(s,native.read(native.manifest(s))['episodes']) for s in [*'ABC',*MAP]];seeds=set();states=set()
 for s,eps in actual:
    for i,e in enumerate(eps,1):
        o=fetch(s,BASE,i);assert o['initial_state_sha256'] not in states and e['sc2_seed'] not in seeds;states.add(o['initial_state_sha256']);seeds.add(e['sc2_seed'])
 native.write(HERE/'reports'/'two_round_partition.json',dict(distinct_native_formal_initial_states=len(states),distinct_formal_sc2_seeds=len(seeds),main_paired_runs=1200,additional_previous_reference_runs=300,source_sets={k:[Path(p).stem for p in x] for k,x in subsets.items()},overlap=overlap))
