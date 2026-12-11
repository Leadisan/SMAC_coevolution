"""Fast local search for an unblocked route to ranged attack availability."""
from pathlib import Path
import sys,math
sys.path.insert(0,str(Path(__file__).resolve().parent))
from micro import previous,tools,public,hp,idx,dist,reach
DELTA={2:(0.,1.),3:(0.,-1.),4:(1.,0.),5:(-1.,0.)}
def segment_gap(p,q,x):
    dx,dy=q[0]-p[0],q[1]-p[1]
    t=max(0.,min(1.,((x[0]-p[0])*dx+(x[1]-p[1])*dy)/(dx*dx+dy*dy)))
    return math.hypot(p[0]+dx*t-x[0],p[1]+dy*t-x[1])
def route(s,a,e,routes,orig,method):
    u=s['allies'][a];start=u['position'];target=s['visible_enemies'][e];goal=target['position']
    limit=min(reach(u,target),s['relations'][a][e]['smac_attack_distance_limit'])-.23
    step=1.4765625
    opt=[(0.,start,None,None)]
    obstacles=[(k,z['position'],z['radius']+u['radius']+.1) for k,z in s['allies'].items() if k!=a and z['alive']]
    selected=None
    for h in range(3):
        new=[]
        for old_cost,p,first,back in opt:
            for act,(dx,dy) in DELTA.items():
                if back==act:continue
                if first is None and str(act) not in s['movement_candidates'][a]:continue
                q=p[0]+step*dx,p[1]+step*dy
                if min(*q,32-q[0],32-q[1])<.8:continue
                ob=0.
                for b,xy,r in obstacles:
                    if b in routes and h:xy=routes[b]
                    g=segment_gap(p,q,xy)
                    if dist(q,xy)>dist(p,xy)+.1 and dist(p,xy)<r:continue
                    ob+=max(0.,r-g)**2
                travel=old_cost+.4+5*ob
                g=max(0.,dist(q,goal)-limit)
                value=travel+1.65*g + .025*dist(q,goal)
                if first is None:primary=act
                else:primary=first
                key=(value,primary!=orig,primary)
                if selected is None or key<selected:selected=key
                if g>.01 and h<2:new.append((travel,q,primary,{2:3,3:2,4:5,5:4}[act]))
        opt=new
    return selected[-1] if selected else orig
class TeamPolicy:
    def __init__(self,variant):
        self.variant=variant;self.base=previous.TeamPolicy();self.last={};self.blocked={};self.eligible=None
    def act(self,payload,base_actions):
        s=payload['state'];orig=self.base.act(payload,base_actions);orders=orig.copy();live=public(s);foes=s['visible_enemies']
        self.telemetry={'events':{},'variant':self.variant}
        if self.eligible is None:self.eligible=(sum(u['unit_type_id']==74 for u in live.values())>=3 and all(u['unit_type_id']!=4 for u in live.values()))
        if not self.eligible:return orders
        # Only reroute a player whose last submitted movement produced almost
        # no observable translation. Track state from the team's own snapshots.
        for a,u in live.items():
            if a in self.last:
                prev,lastact=self.last[a]
                stalled=(lastact in DELTA and dist(prev,u['position'])<.40)
                self.blocked[a]=self.blocked.get(a,0)+1 if stalled else 0
        staged=self.base.telemetry['controller']=='muster_contact' and self.base.original.controller.muster.phase!='combat'
        if foes and not staged:
            routes={}
            for a,u in live.items():
                if u['unit_type_id']!=74:continue
                i=idx(a);pos=u['position']
                direct=[e for e in foes if tools.legal_shot(s,a,e)];cd=u['weapon_cooldown_loops']
                if direct:
                    if self.variant=='rankgate' and cd>8:
                        stuck=[b for b,h in live.items() if b!=a and self.blocked.get(b,0)>0 and dist(pos,h['position'])<3]
                        if not stuck:continue
                        best=max((sum(min(2.,dist(q,live[b]['position'])) for b in stuck),j,q) for j,q in tools.destinations(s,a) if any(dist(q,foes[e]['position'])<s['relations'][a][e]['smac_attack_distance_limit']-.1 for e in direct)) if any(any(dist(q,foes[e]['position'])<s['relations'][a][e]['smac_attack_distance_limit']-.1 for e in direct) for _,q in tools.destinations(s,a)) else None
                        if best and best[0]>sum(min(2.,dist(pos,live[b]['position'])) for b in stuck)+.35:orders[i]=best[1]
                elif orig[i] in DELTA:
                    if self.variant=='unblock' and self.blocked.get(a,0)<1:continue
                    e=min(foes,key=lambda k: (dist(pos,foes[k]['position'])+.004*hp(foes[k])))
                    orders[i]=route(s,a,e,routes,orig[i],self.variant)
                if orders[i]!=orig[i]:self.telemetry['events'][a]={'prev':orig[i],'new':orders[i],'stalled':self.blocked.get(a,0),'direct':len(direct)}
                if orders[i] in DELTA:
                    routes[a]=dict(tools.destinations(s,a)).get(orders[i],pos)
        self.last={a:(u['position'],orders[idx(a)]) for a,u in live.items()}
        return orders
