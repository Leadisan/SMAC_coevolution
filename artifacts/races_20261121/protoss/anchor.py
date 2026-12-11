"""Global opening organized around a Protoss Colossus, then conditional rotation of one bait."""
import sys,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from micro import previous,tools,public,hp,idx,dist,reach,Track
class TeamPolicy:
    def __init__(self,variant):
        self.base=previous.TeamPolicy();self.variant=variant;self.age=0;self.leader=None;self.anchor=None;self.done=False;self.bait=None;self.track=Track()
    def act(self,payload,base_actions):
        state=payload['state'];live=public(state);foes=state['visible_enemies']
        raw=self.base.act(payload,base_actions);self.age+=1;orders=raw.copy()
        self.telemetry={'variant':self.variant,'events':{},'leader':self.leader}
        if self.variant.startswith('escort') or self.variant=='hook':
            self.opening(state,live,foes,orders)
        if self.variant in ('tether','tether_late','hook'):
            self.track.update(state)
            self.tether(state,live,foes,orders)
        return orders
    def act_as(self,orders,a,act,why):
        if act!=orders[idx(a)]:self.telemetry['events'][a]=[orders[idx(a)],act,why]
        orders[idx(a)]=act
    def opening(self,s,live,foes,orders):
        if self.done or self.age>20 or len(live)!=5 or self.base.telemetry['controller']!='muster_contact':return
        giants=[a for a,v in live.items() if v['unit_type_id']==4]
        if not giants:return
        coords={a:u['position'] for a,u in live.items()}
        if self.leader is None:
            def cost(a):
                distance=sorted(dist(coords[a],xy) for xy in coords.values())
                return distance[2]+.4*distance[4]+.35*coords[a][0]
            self.leader=min(giants,key=cost)
            self.anchor=coords[self.leader]
            if self.variant=='escort_back':
                self.anchor=(max(2.,self.anchor[0]-3.),self.anchor[1])
        joined=sum(dist(xy,coords[self.leader])<=5.5 for xy in coords.values())
        if joined>=5 or (joined>=4 and any(sum(tools.legal_shot(s,a,e) for a in live)>=2 for e in foes)):
            self.done=True;return
        for a,u in live.items():
            hit=[e for e in foes if tools.legal_shot(s,a,e)]
            if hit and u['weapon_cooldown_loops']<=8:
                old=tools.attack_target(orders,a);e=old if old in hit else min(hit,key=lambda k:hp(foes[k]))
                act=6+idx(e)
            else:
                if self.variant=='escort_live':
                    point=coords[self.leader]
                    if a==self.leader:
                        danger=[e for e,v in foes.items() if dist(v['position'],u['position'])<=reach(v,u)+1.6]
                        if danger and u['weapon_cooldown_loops']>6:
                            opts=[(min(dist(pos,foes[e]['position']) for e in danger)-.2*sum(dist(pos,y) for y in coords.values())/5,act) for act,pos in tools.destinations(s,a)]
                            if opts:self.act_as(orders,a,max(opts)[1],'giant_spacing');continue
                else:point=self.anchor
                # Assign front slots by lateral starting position. Share a firing
                # neighborhood, leave the centre free for the large Colossus.
                if a!=self.leader:
                    ahead=2.6 if u['unit_type_id']==73 else .35
                    point=(point[0]+ahead,point[1]+1.5*(idx(a)%3-1))
                if dist(coords[a],point)<=1.6:act=1
                else:act,_=tools.move_toward(s,a,point,1)
            self.act_as(orders,a,act,'leader_open')
    def tether(self,s,live,foes,orders):
        if not foes or len(live)<2 or (self.variant=='tether_late' and len(live)>3):return
        cands=[]
        for a,u in live.items():
            here=u['position'];es=[e for e,v in foes.items() if self.track.follow[e]==a and dist(here,v['position'])<reach(v,u)+1.8]
            if not es:continue
            helpers={e:[b for b in live if b!=a and tools.legal_shot(s,b,e)] for e in es}
            e=max(es,key=lambda k:len(helpers[k]))
            n=len(helpers[e])
            if n<1:continue
            dmg=u['health_lost_since_previous_decision']+u['shield_lost_since_previous_decision']
            if self.bait!=a and (dmg<12 or len(es)<2):continue
            if u['unit_type_id']==4 and len(es)<3:continue
            cand=(len(es),n, dmg+4*(a==self.bait),a,e,es)
            cands.append(cand)
        if not cands:self.bait=None;return
        _,_,_,a,e,es=max(cands);self.bait=a;u=live[a]
        def value(pos):
            f=foes[e];v=dist(pos,f['position'])-reach(f,u)
            return sum(min(2., dist(pos,foes[k]['position'])-reach(foes[k],u)) for k in es) -.25*max(0.,dist(pos,(16,16))-12)
        opts=[(value(pos),act) for act,pos in tools.destinations(s,a)]
        if not opts or max(opts)[0]<=value(u['position'])+.2:return
        self.act_as(orders,a,max(opts)[1],'tether')
