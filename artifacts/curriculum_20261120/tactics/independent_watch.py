"""Read both independent bait arms as player 2. These snapshots are never model inputs."""
from concurrent.futures import ProcessPoolExecutor
import sys
from confirm_bait import HERE, ROOT, ARM, BASE, SPLIT, N, run, read, link
import replay_watch
replay_watch.HERE=HERE


if __name__=='__main__':
    n=int(sys.argv[1]);workers=int(sys.argv[2])
    jobs=[]
    for arm in (BASE,ARM):
        path=HERE/'offline'/arm
        link(HERE/'games'/SPLIT/arm,path/'references'/'games'/SPLIT/'split_muster')
        for i,ep in enumerate(read(run.manifest(SPLIT))['episodes'][:n],1):
            if (path/'games'/f"{ep['sc2_seed']}.json.gz").is_file():continue
            assert (run.home(SPLIT,arm,i)/'completion.json').is_file()
            jobs.append((arm,i))
    chunks=[]
    for arm in (BASE,ARM):
        indices=[i for a,i in jobs if a==arm]
        chunks.extend((SPLIT,arm,indices[j::workers]) for j in range(min(workers,len(indices))))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        print(list(pool.map(replay_watch.watch_group,chunks)),flush=True)
