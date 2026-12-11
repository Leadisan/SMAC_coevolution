from audit import *
from public import legal,idx,total,gap
from role_audit import enemy_remaining
def metrics(ep,rows,j,end,who,targets,helpers):
    when=rows[end];eligible=0;shots=0;target_shots=0;controlled=0
    for x,y in zip(rows[j:end],rows[j+1:end+1]):
        eligible+=any(sum(legal(x,a,e) for a in helpers if a in x['allies'])>=2 for e in targets if e in x['visible_enemies'])
        for a in helpers:
            if a in x['allies'] and a in y['allies']:
                fired=y['allies'][a][4]>max(0,x['allies'][a][4]-8)+.5;shots+=fired;target_shots+=fired and f"e{x['actions'][idx(a)]-6}" in targets
    def health(r):
        return sum(total(v) for v in r['visible_enemies'].values()) if len(r['visible_enemies'])==enemy_remaining(ep,r['step']) else None
    o=health(rows[j]);n=health(when)
    return dict(frames_with_two_legal_helpers=eligible,helper_shots=shots,helper_shots_explicit_pursuer=target_shots,actor_hp=total(when['allies'][who]) if who in when['allies'] else 0,team_hp=sum(total(u) for u in when['allies'].values()),enemy_hp_loss=o-n if o is not None and n is not None else None)
def one(s,i):
    control,bt=fetch(s,'protected_quorum',i,True);info={}
    trajectories={a:fetch(s,a,i,True) for a in ('lure_pulse','lure_hold')}
    for a,(ep,tr) in trajectories.items():
        j=next(k for k,(x,y) in enumerate(zip(bt,tr)) if x['actions']!=y['actions']);meta=tr[j]['tactic'];actor=meta['actor'];targets=meta['visible_followers'];helpers=meta['helpers'];end=min(j+4,len(tr)-1,len(bt)-1);info[a]=dict(step=j+1,meta=meta,baseline=control['outcome'],arm_outcome=ep['outcome'],old=metrics(control,bt,j,end,actor,targets,helpers),new=metrics(ep,tr,j,end,actor,targets,helpers),seed=ep['sc2_seed'])
    u=trajectories['lure_pulse'][1];v=trajectories['lure_hold'][1];first=next(((j+1,x['actions'],y['actions']) for j,(x,y) in enumerate(zip(u,v)) if x['actions']!=y['actions']),None)
    return dict(branches=info,repeat_vs_single_step=first)
if __name__=='__main__':
 result={s+str(i):one(s,i) for s,i in [('arch_X',13),('arch_D',11)]};native.write(HERE/'reports'/'lure_examples.json',result);print(result)
