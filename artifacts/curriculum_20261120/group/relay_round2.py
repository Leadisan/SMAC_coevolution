from concurrent.futures import ProcessPoolExecutor
from guarded_relay import GuardedRelay
import native_groups as ng
from fit_groups import comp,summary
import sys
ng.GroupSkill=GuardedRelay

def go(phase,workers):
    reg=ng.read(ng.HERE/'development.json')['cases']['2']
    if phase=='dev':
        jobs=[('relay2dev',r['split'],r['idx'],2,'guarded','guarded') for r in reg]
    else:
        jobs=[('relay2fresh','devhold',i,2,a,a) for i in range(49,97) for a in ['base','guarded']]
    ng.batch(jobs,workers)
def report(phase):
    rows=[]
    for p in sorted((ng.HERE/'games'/phase/'2').glob('*/guarded/result.json')):
        opp=p.parents[1].name
        base=ng.HERE/'games'/('dev' if phase=='relay2dev' else phase)/'2'/opp/'base/result.json'
        now=ng.read(p); rows.append(comp(ng.read(base),now))
    result=summary(rows)
    ng.write(ng.HERE/(phase+'.json'),{'round':'GLM r002. Cover ready and moving front remains in legal reach. Freeze before fresh cases 49..96. Exact directional win test and positive local exchange required.','policy_sha':ng.sha(ng.HERE/'guarded_relay.py'),'result':result,'cases':rows})
    print(result)
if __name__=='__main__':
    if sys.argv[1]=='report':report(sys.argv[2])
    else:go(sys.argv[1],int(sys.argv[2]))
