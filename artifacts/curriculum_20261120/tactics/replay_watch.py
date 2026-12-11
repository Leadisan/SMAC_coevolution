"""Read-only player-2 replay audit for exact target orders during observed bait attempts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import sys
from run_games import HERE, ROOT, link, read, run
sys.path.insert(0,str(ROOT/'artifacts/opponent_skill_audit_20261120/opponent'))
import observe


def watch_group(pack):
    split,arm,indices=pack
    target=HERE/'offline'/arm
    observe.HERE=target
    observe.EVAL=target/'references'
    return observe.run_batch([(split,i) for i in indices])


if __name__=='__main__':
    split,arm,count,w=sys.argv[1:]
    n,workers=int(count),int(w)
    root=HERE/'offline'/arm
    link(HERE/'games'/split/arm,root/'references'/'games'/split/'split_muster')
    scenes=[(i,e['sc2_seed']) for i,e in enumerate(read(run.manifest(split))['episodes'][:n],1)]
    todo=[i for i,seed in scenes if not (root/'games'/f'{seed}.json.gz').exists()]
    chunks=[(split,arm,todo[j::workers]) for j in range(min(len(todo),workers))]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        print(list(ex.map(watch_group,chunks)),flush=True)
