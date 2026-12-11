"""Developer-selected composition strata; all deployment still evaluated on unconditional panels."""
import sys
from concurrent.futures import ProcessPoolExecutor
from run import read,manifest
from budgeted import guarded
if __name__=='__main__':
    s,arms,breed,n=sys.argv[1:];games=read(manifest(s))['episodes']
    assert s in ('dev','refine','devB')
    ids=[e['index'] for e in games if breed in e['episode_config']['team_gen']['ally_team']][:int(n)]
    print(ids,flush=True)
    jobs=[(s,a,i) for i in ids for a in arms.split(',')]
    with ProcessPoolExecutor(12) as pool:list(pool.map(guarded,jobs))
