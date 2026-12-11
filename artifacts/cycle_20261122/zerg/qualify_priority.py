from warmpool import *
if __name__=='__main__':
 arms=['forecast','clean_end_17','finish_ready_17','finish_weak_17','finish_last_17'];jobs=[('qualify',a,i) for i in range(30) for a in arms]
 with ProcessPoolExecutor(4) as pool:
    for k in range(36):
        todo=[j for j in jobs if not (HOME/'games'/j[0]/j[1]/f'{j[2]:03d}'/'result.json').exists()]
        if not todo:break
        # Complement the ordinary queue with unused offsets. Each still shares the same single set of 15 slot locks.
        ns=list(pool.map(worker,[(offset,list(reversed(todo))) for offset in (6,9,12,14)]));print(ns,flush=True)
        if not sum(ns):break
