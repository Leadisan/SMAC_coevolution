"""Replay-equivalent all-ranged guard on the first deficit-option change; new data remain distinct."""
from audit import *
from collections import Counter
if __name__=='__main__':
 out={}
 for s in ['arch_D','arch_V','arch_X','arch_Y','learn','check','fresh']:
    result=compare(s,'recover_draw','protected_quorum',True);sample=Counter()
    for c in result['cases']:
        accept=bool(c.get('bound')) and all(v['type'] in (4,74) for v in c['bound'].values());base=c['base']=='win';new=c['candidate']=='win' if accept else base
        sample.update(n=1,base=int(base),wins=int(new),acted=int(accept),gain=int(new>base),loss=int(new<base))
    out[s]=dict(sample);print(s,dict(sample))
 (HERE/'reports'/'exploratory_recovery_gate.json').write_text(json.dumps(dict(note='Selection informed by archival first arms. Values correspond to the whole actually replayed branch chosen at first discrepancy against P1, not P2. Limited unselected develop support is not a promotion.',panels=out),indent=1)+'\n')
