"""Finite game-specific rollouts decide whether a single move is worth one lost shot."""
from protect import TeamPolicy as Learned
from policy1 import dist,idx,endpoints,damage
import math
DIR={2:(0,1),3:(0,-1),4:(1,0),5:(-1,0)}
R={48:5,51:6,54:4};PERIOD={48:14,51:25,54:8}
def step(p,q,length):
    d=dist(p,q)
    if d<=.01:return p
    t=min(1,length/d)
    return (p[0]+t*(q[0]-p[0]),p[1]+t*(q[1]-p[1]))
class TeamPolicy:
    def __init__(self):
        self.inner=Learned();self.orders={};self.variant='main';self.t=0
    def act(self,s,base):
        orig,mode=self.inner.act(s,base);self.t+=1
        own={a:u for a,u in s['allies'].items() if u['alive']};enemy=s['visible_enemies']
        fighters=[a for a in own if own[a]['unit_type_id']!=54];targets=[e for e in enemy if enemy[e]['unit_type_id']!=54]
        if not fighters or not targets or not self.inner.spread:return orig,mode
        ids=list(own)+list(enemy);N=len(own);units=[own.get(k) or enemy[k] for k in ids]
        kind=[u['unit_type_id'] for u in units];orig_pos=[tuple(u['position']) for u in units]
        hp0=[u['health'] for u in units];fidx=[ids.index(a) for a in fighters];eidx=[ids.index(e) for e in targets]
        gun={i:[j for j in (eidx if i<N else fidx) if kind[i]!=51 or kind[j]!=54] for i in fidx+eidx}
        fire={(i,j):damage(units[i],units[j]) for i in fidx+eidx for j in gun[i]}
        reach={(i,j):R[kind[i]]+units[i]['radius']+units[j]['radius'] for ij in gun.items() for i in [ij[0]] for j in ij[1]}
        # Re-use the learned public classifier to bind enemy movement, with no
        # replay-only orders, hidden cooldown, seed or unseen enemy position.
        current=self.inner.tracker.past[-1]
        tf=self.inner.tracker
        import copy
        history=tf.past;tf.past=history[:-1]
        try:features=tf.observe(*current)
        finally:tf.past=history
        marks={}
        for e,items in features.items():
            if e not in targets:continue
            es=ids.index(e);scores=[(sum(x*w for x,w in zip(v,self.inner.weights)),a) for a,v in items.items() if a in fighters]
            if scores:marks[es]=ids.index(max(scores)[1])
        if not marks:return orig,mode
        def pressure(i):
            return sum(fire.get((e,i),0)*(1 if marks.get(e)==i else .09) / PERIOD[kind[e]] for e in eidx if (e,i) in reach and dist(orig_pos[e],orig_pos[i])<reach[e,i]+2)
        focus=max(fidx,key=lambda i:pressure(i)*(1+20/(hp0[i]+12)))
        if pressure(focus)<.28:return orig,mode
        old=orig[idx(ids[focus])];choices={old,1,*[a for a,p in endpoints(s,ids[focus])],*[6+idx(e) for e in targets if s['relations'][ids[focus]][e]['smac_attack_available']]}
        def rollout(act):
            hp=hp0.copy();pos=orig_pos.copy();cd=[u.get('weapon_cooldown_loops',0) if i<N else (6 if any(own[a]['health_lost_since_previous_decision']>0 for a in fighters) else 0) for i,u in enumerate(units)]
            move_cmd=[orig[idx(k)] for k in ids[:N]];move_cmd[focus]=act
            for t in range(12):
                hp_delta=[0.]*len(hp);next_pos=pos.copy()
                for i in range(len(hp)):
                    if hp[i]<=0:continue
                    if kind[i]==54:
                        team=fidx if i<N else eidx;candidates=[j for j in team if 0<hp[j]<units[j]['max_health'] and dist(pos[i],pos[j])<4.8]
                        if candidates:hp_delta[min(candidates,key=lambda j:hp[j]/units[j]['max_health'])]+=2.3
                        continue
                    foes=[j for j in gun[i] if hp[j]>0]
                    if not foes:continue
                    candidates=[j for j in foes if dist(pos[i],pos[j])<=reach[i,j]]
                    cmd=move_cmd[i] if i<N and t<(4 if i==focus else 2) else None
                    if cmd in DIR:
                        dx,dy=DIR[cmd];next_pos[i]=(max(.7,min(31.3,pos[i][0]+dx*.5625)),max(.7,min(31.3,pos[i][1]+dy*.5625)));continue
                    if i>=N and marks.get(i) in foes:target=marks[i]
                    elif cmd is not None and cmd>=6 and 'e'+str(cmd-6) in ids and ids.index('e'+str(cmd-6)) in foes:target=ids.index('e'+str(cmd-6))
                    elif candidates:
                        target=min(candidates,key=lambda j:(hp[j]/fire[i,j] if i<N else dist(pos[i],pos[j])))
                    else:target=min(foes,key=lambda j:dist(pos[i],pos[j]))
                    if dist(pos[i],pos[target])<=reach[i,target]:
                        if cd[i]<=0:hp_delta[target]-=fire[i,target];cd[i]=PERIOD[kind[i]]
                    elif cmd!=1:next_pos[i]=step(pos[i],pos[target],.5625)
                hp=[max(0,min(units[i]['max_health'],x+d)) for i,(x,d) in enumerate(zip(hp,hp_delta))];pos=next_pos;cd=[max(0,x-4) for x in cd]
            def value(team):
                return sum(1.0*hp[i]+(40 if hp[i]>0 else 0)+(12*min(hp[i],18)/18) for i in team)
            return value(fidx)-value(eidx)
        scores={k:rollout(k) for k in choices}; new=max(choices,key=lambda k:(scores[k],k==old,-k))
        if scores[new]>scores[old]+(16 if self.variant=='main' else 6):
            orig[idx(ids[focus])]=new;mode='forecast_override'
        return orig,mode
