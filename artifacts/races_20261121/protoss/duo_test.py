from persistent import job,ProcessPoolExecutor
from experiment import HERE,native,register
from assess import game
import sys
if __name__=='__main__':
 s=sys.argv[1];arms=sys.argv[2:];m=native.read(native.manifest(s));eligible=[]
 for arm in arms:register(arm,'duo_window.py',[HERE/'micro.py'])
 for i,ep in enumerate(m['episodes'],1):
    _,rows=game(s,'four_unit',i,True)
    if any(len(r['allies'])==2 and r['visible_enemies'] for r in rows):eligible.append(i)
 native.write(HERE/f'duo_eligible_{s}.json',{'eligible':eligible,'split':s,'population':len(m['episodes']),'eligibility':'Two living allies and any visible foe in incumbent, does not use the outcome.'});print('eligible',len(eligible),flush=True)
 jobs=[(s,a,i) for i in eligible for a in arms]
 with ProcessPoolExecutor(4) as pool:
    for _ in pool.map(job,jobs):pass
 print('complete',len(jobs),flush=True)
