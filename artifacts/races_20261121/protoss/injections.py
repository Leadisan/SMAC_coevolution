from persistent import job,ProcessPoolExecutor
from experiment import native,HERE,register
arms={'fan':[('D',55)],'unblock':[('V',26),('V',52)],'tether':[('D',25),('D',31),('D',32)],'openlane':[('V',26),('V',63),('D',61)]}
files=[HERE/n for n in ('micro.py','anchor.py','pathing.py','fan.py')]
jobs=[]
for a,scenes in arms.items():
 for arm in (f'one_{a}',f'omit_{a}'):
    register(arm,'surgery.py',files);jobs.extend((s,arm,i) for s,i in scenes)
if __name__=='__main__':
 with ProcessPoolExecutor(4) as pool:
    for _ in pool.map(job,jobs):pass
 print('completed',len(jobs),flush=True)
