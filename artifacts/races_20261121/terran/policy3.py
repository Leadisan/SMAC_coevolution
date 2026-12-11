"""Switch between a formation phase fitted on separated Terran starts and public combat."""
import statistics
from policy2 import TeamPolicy as Press
from policy1 import dist,endpoints,idx,attack,towards,center

class TeamPolicy(Press):
    def __init__(self):
        super().__init__()
        self.preset='clock'
        self.layout='rear'
        self.phase='start';self.slots={}
    def act(self,s,old):
        orders,_=super().act(s,old)
        live={a:u for a,u in s['allies'].items() if u['alive']}
        troops={a:u for a,u in live.items() if u['unit_type_id']!=54}
        foes={e:u for e,u in s['visible_enemies'].items() if u['unit_type_id']!=54}
        if self.phase=='start':
            if self.diameter<=6:self.phase='combat'
            else:
                self.phase='regroup'
                positions=[u['position'] for u in live.values()];xs=sorted(p[0] for p in positions);ys=sorted(p[1] for p in positions)
                toward=1 if statistics.median(xs)<=16 else -1
                if toward<0:xs.reverse()
                x=xs[1]
                if self.layout=='wall':x=2 if toward==1 else 30
                if self.layout=='corner':
                    x=3 if toward==1 else 29
                y=statistics.median(ys)
                if self.layout=='corner':y=ys[1] if y<=16 else ys[-2]
                if self.layout=='cluster':
                    friend=min(troops,key=lambda a:sum(min(8,dist(troops[a]['position'],p)) for p in positions)+.42*toward*troops[a]['position'][0])
                    fp=troops[friend]['position'];x=fp[0]-2.7*toward;y=fp[1]
                order=sorted(live,key=lambda a:live[a]['position'][1])
                for i,a in enumerate(order):self.slots[a]=[max(1.3,min(30.5,x)),max(1.3,min(30.5,y+(i-2)*.8))]
        if self.phase!='regroup':return orders,self.layout+'/combat'
        distances={a:dist(u['position'],self.slots[a]) for a,u in live.items()};near=sum(v<3.2 for v in distances.values())
        reach={a:[e for e in foes if s['relations'][a][e]['smac_attack_available']] for a in troops}
        contact=sum(bool(v) for v in reach.values())
        if near>=min(4,len(live)) and (max(distances.values())<=6 or contact>=3) or self.t>28 or len(troops)<2:
            self.phase='combat';return orders,self.layout+'/release'
        for a,u in live.items():
            if u['unit_type_id']==54 and s['heal_candidates'].get(a):continue
            if reach.get(a) and distances[a]<=3.2 and u['weapon_cooldown_loops']<=8:
                orders[idx(a)]=attack(min(reach[a],key=lambda e:foes[e]['health']))
            else:orders[idx(a)]=towards(s,a,self.slots[a]) if distances[a]>1.1 else 1
        return orders,self.layout+'/regroup'
