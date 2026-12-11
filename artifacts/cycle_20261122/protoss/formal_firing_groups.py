"""Post-freeze descriptive P1/P2 audit. Label the first changed action and include identical trajectories."""
from previous_reference import *
from collections import defaultdict,Counter
def extract():
    b='protected_quorum';a='cost_team';groups=defaultdict(Counter);ids=defaultdict(list)
    for s,ref in MAP.items():
        for i in range(1,101):
            old,br=fetch(ref,b,i,True);new,nr=fetch(s,a,i,True);category='identical_actions'
            for x,y in zip(br,nr):
                if x['actions']==y['actions']:continue
                t=y['tactic'];d=t.get('duel',{}).get('changes',{});u=t.get('upper',{});state=y['allies']
                if d:category='endgame_'+str(len(state))
                elif u.get('branch')=='lure_pulse':category='lure'
                elif u.get('branch')=='wave_press':category='isolated_target'
                else:category='other'
                break
            g=groups[category];base=old['outcome']=='win';w=new['outcome']=='win';g.update(n=1,old=int(base),new=int(w),gains=int(w>base),losses=int(w<base));ids[category].append([s,i])
            if category=='identical_actions':assert len(br)==len(nr) and old['outcome']==new['outcome']
    assert sum(r['n'] for r in groups.values())==300
    return dict(groups={k:dict(v) for k,v in groups.items()},cases=ids,interpretation='Post-freeze first realized action difference versus the previous deployment. A later interacting event can contribute to a win; this categorization is descriptive, not component-level causal credit.')
if __name__=='__main__':
 while not (HERE/'reports'/'holdA_round2_vs_round1.json').exists():time.sleep(10)
 z=extract();native.write(HERE/'reports'/'round2_first_changed_skill.json',z);print(z['groups'])
