from warmpool import *
if __name__=='__main__':
 settings=env.read(HOME/'third_candidate_qualification.json');arms=['forecast',*settings['selection']]
 jobs=[(s,a,i) for i in range(48) for s in ('qualify3','qualify4') for a in arms]
 with ProcessPoolExecutor(8) as pool:
    for rep in range(60):
        todo=[z for z in jobs if not (HOME/'games'/z[0]/z[1]/f'{z[2]:03d}'/'result.json').exists()]
        if not todo:break
        offsets=[n for n in range(15) if (n*7+3)%15 in (0,2,4,6,8,10,12,14)]
        counts=list(pool.map(worker,[(n+15*rep,todo) for n in offsets]));print('completed',counts,len(todo),flush=True)
        if not sum(counts):break
