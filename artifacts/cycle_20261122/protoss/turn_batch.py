from history import *
from enemy_turns import propose
if __name__=='__main__':
 records=[];jobs=[];sources=['arch_D','arch_V','arch_X','learn','check']
 for i in range(1,49):
    for s in sources:
        exact=fetch(s,'protected_quorum',i,True)
        source='protected_quorum'
        if not exact:
            source='expanded_switch'
            exact=archived(s[5:],i,'expanded',True) if s.startswith('arch_') else fetch(s,NONGIANT,i,True)
        if not exact:continue
        _,tr=exact
        first=next((r['step'] for r in tr if propose(r,r['actions'],'turn_focus')),None)
        if first:
            records.append(dict(panel=s,scene=i,source=source,first=first));jobs.extend((s,a,i) for a in ('protected_quorum','turn_pulse','turn_focus'))
 (HERE/'reports'/'return_fire_case_selection.json').write_text(json.dumps(records,indent=1)+'\n');print('opportunities',len(records),flush=True);run(jobs,5)
