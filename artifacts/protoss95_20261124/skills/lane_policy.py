"""A learned lower movement skill proposes a legal detour around observed traffic."""
import importlib.util
import json
import math
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT/'artifacts/races_20261121/specialist'))
from giant_cover_switch import TeamPolicy as Incumbent
from micro import reach
spec=importlib.util.spec_from_file_location('native_movement_features',HERE/'movement_estimate.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

class TeamPolicy:
    def __init__(self,variant):
        self.base=Incumbent('giant_cover_switch')
        self.tree=json.loads((HERE/'movement_tree.json').read_text())['tree']
        self.variant=variant
        self.previous={};self.last={};self.telemetry={}

    def step(self,now,prev,orders,a,d):
        f=m.features(now,prev,orders,a,d)
        fwd,side=m.predict(self.tree,f)
        kind,p=now[a];scale=m.SPEED[kind];vx,vy=m.DIRS[d]
        return (p[0]+scale*(fwd*vx-side*vy),p[1]+scale*(fwd*vy+side*vx)),fwd

    def act(self,payload,old):
        s=payload['state'];base=self.base.act(payload,old);now=m.public(s)
        self.telemetry={};opts=[]
        projected=dict(now)
        for k,(kind,p) in now.items():
            prior=self.previous.get(k,(kind,p))[1]
            projected[k]=(kind,(p[0]+.55*(p[0]-prior[0]),p[1]+.55*(p[1]-prior[1])))
        for a,u in s['allies'].items():
            if not u['alive']:continue
            i=int(a[1:]);d=base[i]
            if d not in m.DIRS:continue
            kind,p=now[a];vx,vy=m.DIRS[d]
            f=m.features(now,self.previous,self.last,a,d)
            if self.variant=='lane_verified' and (self.last.get(a)!=d or f[2]>.42*m.SPEED[kind]):continue
            q,est=self.step(now,self.previous,self.last,a,d)
            if est>.69:continue
            # Preserve an evasive action when the detour would newly enter enemy weapon range.
            foes=s['visible_enemies']
            risk=lambda pos:sum(max(0., min(2.,reach(v,u)+.55-math.dist(pos,v['position']))) for v in foes.values())
            def follow(start,pos):
                world=dict(projected);world[a]=(kind,pos)
                q2,_=self.step(world,now,{a:start},a,d)
                return (q2[0]-p[0])*vx+(q2[1]-p[1])*vy
            going=follow(d,q)
            for short in s['movement_candidates'][a]:
                turn=int(short);dx,dy=m.DIRS[turn]
                if vx*dx+vy*dy:continue
                dest,possible=self.step(now,self.previous,self.last,a,turn)
                if possible<.50:continue
                if risk(dest)>risk(q)+.15:continue
                advance=follow(turn,dest);gain=advance-going
                if gain>.19*m.SPEED[kind]:
                    opts.append((gain,a,turn,est,possible,going,advance))
        final=base.copy()
        if opts:
            gain,a,turn,est,possible,going,advance=max(opts);i=int(a[1:]);final[i]=turn
            self.telemetry={'actor':a,'requested':base[i],'command':turn,'expected_forward':round(est,3),'lateral_option_forward':round(possible,3),'old_two_beat_progress':round(going,3),'new_two_beat_progress':round(advance,3)}
        self.previous=now
        self.last={f'u{i}':v for i,v in enumerate(final)}
        return final
