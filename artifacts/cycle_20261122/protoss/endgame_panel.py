from history import *
if __name__=='__main__':
 jobs=[];stats=[]
 for i in range(1,65):
    for s in ('arch_D','arch_V','arch_X','learn','check','fresh'):
        if i>len(native.read(native.manifest(s))['episodes']):continue
        b=fetch(s,'protected_quorum',i,True)
        if not b:b=archived(s[5:],i,'expanded',True) if s.startswith('arch_') else fetch(s,NONGIANT,i,True)
        if not b:continue
        e,tr=b
        if any(len(r['allies'])<=2 and r['visible_enemies'] for r in tr):
            stats.append((s,i));jobs.extend((s,a,i) for a in ('protected_quorum','duo_primary','duo_chain'))
 native.write(HERE/'reports'/'last_pair_opportunities.json',stats);print('natural endgame pairs',len(stats),flush=True);run(jobs,5)
