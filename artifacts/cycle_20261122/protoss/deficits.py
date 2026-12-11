from history import *
from recover_deficit import trigger
if __name__=='__main__':
 records=[];jobs=[]
 for i in range(1,225):
    for s in ('arch_D','arch_V','arch_X','arch_Y','learn','check','fresh'):
        if i>len(native.read(native.manifest(s))['episodes']):continue
        b=fetch(s,'protected_quorum',i,True)
        if not b:b=archived(s[5:],i,'expanded',True) if s.startswith('arch_') else fetch(s,NONGIANT,i,True)
        if not b:continue
        ep,tr=b;first=next((r['step'] for r in tr if trigger(r)),None)
        if first:records.append(dict(s=s,i=i,first=first));jobs.extend((s,a,i) for a in ('protected_quorum','recover_burst','recover_draw'))
 native.write(HERE/'reports'/'deficit_opportunities.json',records);print(len(records),flush=True);run(jobs,6)
