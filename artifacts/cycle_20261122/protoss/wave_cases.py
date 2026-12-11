from history import *
from isolate_wave import opportunity
if __name__=='__main__':
 cases=[];jobs=[]
 for i in range(1,65):
    for s in ('arch_D','arch_V','learn','check','fresh'):
        b=fetch(s,'protected_quorum',i,True)
        if not b:b=archived(s[5:],i,'expanded',True) if s.startswith('arch_') else fetch(s,NONGIANT,i,True)
        if not b:continue
        _,tr=b;opp=next(((r['step'],z) for r in tr[:30] if (z:=opportunity(r)) is not None),None)
        if not opp:continue
        cases.append(dict(s=s,i=i,step=opp[0],target=opp[1][1]));jobs.extend((s,a,i) for a in ['protected_quorum','wave_press','wave_shoot'])
 native.write(HERE/'reports'/'isolate_development_selection.json',cases);print('wave opportunities',len(cases),flush=True);run(jobs,6)
