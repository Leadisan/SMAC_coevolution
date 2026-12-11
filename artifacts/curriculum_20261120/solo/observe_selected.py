from concurrent.futures import ProcessPoolExecutor
from run_solo import HERE,read
from enemy_observe import work

if __name__=='__main__':
    cohort=read(HERE/'coverage_selected.json')['public_cases']
    jobs=[]
    for s in cohort:
        folder=HERE/'games/coverage3'/f"{s['idx']:03}"
        for mode in ('baseline','shoot','space3.5'):
            p=folder/mode/'result.json';j=read(p)
            if (mode=='baseline' or j['changed']) and not p.with_name('enemy_fire.json').is_file():
                jobs.append(p)
    with ProcessPoolExecutor(max_workers=6) as pool:print(list(pool.map(work,[jobs[i::6] for i in range(6)])))
