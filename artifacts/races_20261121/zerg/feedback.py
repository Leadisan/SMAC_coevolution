from analyze import *
import collections
def summarize(s,ref,cand):
    gs=[get(s,n) for n in (ref,cand)];paired=sorted(set(gs[0])&set(gs[1]));delta=Counter();firsts=Counter();examples={};counts=Counter()
    for i in paired:
        a,b=gs[0][i],gs[1][i]; t,u=trace(s,ref,i),trace(s,cand,i);d=int(b['outcome']=='win')-int(a['outcome']=='win');delta[d]+=1
        for p,q in zip(t,u):
            if p[1:3]!=q[1:3]:break
            ids=[j for j,x in enumerate(p[3]) if x!=q[3][j]]
            if not ids:continue
            j=ids[0];who='u'+str(j);v=p[1][who]
            tag=(len(p[1]),v[0],('fire' if p[3][j]>=6 else 'move' if p[3][j]>=2 else 'stop'),('fire' if q[3][j]>=6 else 'move' if q[3][j]>=2 else 'stop'))
            firsts[tag]+=1;counts[d]+=1
            end=min(len(t),len(u),p[0]+5)-1
            def local(rows):
                z=rows[end];mine=sum(v[2] for v in z[1].values());other=sum(v[2] for v in z[2].values());stable=set(z[2])==set(p[2]);return [round(mine,1),round(other,1),stable]
            row=dict(seed=b['seed'],step=p[0],who=who,actor_type=v[0],survivors=len(p[1]),visible_foes=len(p[2]),before=p[3],after=q[3],outcomes=[a['outcome'],b['outcome']],end_step=end,public_hp_reference=local(t),public_hp_candidate=local(u),actor_cooldown=v[3])
            examples.setdefault(str(d),[])
            if len(examples[str(d)])<4:examples[str(d)].append(row)
            break
    return dict(paired=len(paired),outcomes=dict(delta),first_action_changes_by_outcome=dict(counts),most_common_first_actions=[list(k)+[v] for k,v in firsts.most_common(8)],examples=examples)
if __name__=='__main__':
    s,ref,*arms=sys.argv[1:];print(json.dumps({a:summarize(s,ref,a) for a in arms},ensure_ascii=False,indent=2))
