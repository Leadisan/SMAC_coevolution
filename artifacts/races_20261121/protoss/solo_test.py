from persistent import job,ProcessPoolExecutor
from experiment import HERE,native,register
from assess import game
import sys
if __name__=='__main__':
 s=sys.argv[1];arms=sys.argv[2:];m=native.read(native.manifest(s));eligible=[]
 for arm in arms:register(arm,'solo_window.py',[HERE/'micro.py'])
 for i,ep in enumerate(m['episodes'],1):
    _,rows=game(s,'four_unit',i,True)
    if any(len(r['allies'])==1 and len(r['visible_enemies'])==1 and next(iter(r['allies'].values()))[0] in (4,74) for r in rows):eligible.append(i)
 print('eligible',len(eligible),flush=True)
 for_save={'eligible':eligible,'split':s,'population':len(m['episodes']),'eligibility':'frozen four_unit trajectory reaches one living ranged ally and one visible enemy, independent of win/loss. All other scenes have exact identity up to termination.'};native.write(HERE/f'solo_eligible_{s}.json',for_save)
 jobs=[(s,a,i) for i in eligible for a in arms]
 with ProcessPoolExecutor(4) as pool:
    for _ in pool.map(job,jobs):pass
 print('complete',len(jobs),flush=True)
