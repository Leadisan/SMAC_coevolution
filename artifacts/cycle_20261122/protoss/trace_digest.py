"""Curated measured development interventions, validation examples are labeled and no official receipts are opened."""
from audit import *
from public import idx,total
from role_audit import enemy_remaining
def branch_metrics(ep,rows,j,k,a,e):
    hp=lambda turn:sum(total(v) for v in turn['allies'].values())
    def enemy(r):
        return sum(total(v) for v in r['visible_enemies'].values()) if len(r['visible_enemies'])==enemy_remaining(ep,r['step']) else None
    fired=0;targeted=0;who_hit=[]
    for x,y in zip(rows[j:k],rows[j+1:k+1]):
        if a not in x['allies'] or a not in y['allies']:continue
        before=x['allies'][a][4];after=y['allies'][a][4];new=after>max(0,before-8)+.5
        fired+=new;targeted+=bool(new and e and x['actions'][idx(a)]==6+idx(e))
    p=rows[j];q=rows[k];en0=enemy(p);en1=enemy(q)
    return dict(fired=fired,shot_with_bound_target=targeted,team_hp_start=hp(p),team_hp_end=hp(q),actor_hp_end=total(q['allies'][a]) if a in q['allies'] else 0,ensured_enemy_loss=(en0-en1) if en0 is not None and en1 is not None else None,end_enemy_visible=e in q['visible_enemies'] if e else None,legal_attacks_at_start=[n-6 for n,v in enumerate(p['masks'][idx(a)]) if n>=6 and v],end_team_size=len(q['allies']))
def witness(s,i,arm,base):
    r=compare(s,arm,base,True);c=next(z for z in r['cases'] if z['i']==i);be,bt=archived(s[5:],i,'expanded',True) if s.startswith('arch_') else fetch(s,base,i,True);ne,nt=fetch(s,arm,i,True);j=c['step']-1;k=min(j+4,len(bt)-1,len(nt)-1);actor=next(iter(c['bound']));meta=c['hint'];e=meta.get('target',meta.get('pursuer'));change=meta.get('changes',{}).get(actor);e=change[2] if change and not e else e
    return dict(split=s,i=i,arm=arm,base=base,case=c,common_prefix_decisions=j,actor=actor,target=e,horizon=k-j,original=branch_metrics(be,bt,j,k,actor,e),intervention=branch_metrics(ne,nt,j,k,actor,e),original_replay=be['replay'],intervention_replay=ne['replay'])
if __name__=='__main__':
 plan=[('learn',10,'pair_release',NONGIANT),('learn',18,'pair_release',NONGIANT),('learn',30,'pair_release',NONGIANT),('check',2,'pair_release',NONGIANT),('arch_D',14,'rare_retap',NONGIANT),('arch_D',29,'duel_team',NONGIANT),('learn',62,'ready_relay',NONGIANT)]
 z=[witness(*p) for p in plan];(HERE/'reports'/'paired_trace_digest.json').write_text(json.dumps(z,indent=2)+'\n')
 for v in z:
    print(v['split'],v['i'],v['arm'],v['target'],v['original']['ensured_enemy_loss'],v['intervention']['ensured_enemy_loss'],v['original']['fired'],v['intervention']['fired'])
