"""Re-enter a Stalker shooting window when its observed firing cadence has actually lapsed."""
from public import *
import importlib.util
spec=importlib.util.spec_from_file_location('shot_clock_choices',HERE/'fire_choices.py');fc=importlib.util.module_from_spec(spec);spec.loader.exec_module(fc)
class TeamPolicy:
    def __init__(self,variant):self.variant=variant;self.base=expanded_switch.TeamPolicy('expanded_switch');self.age=0;self.last_shot={};self.last_grant={};self.cd={};self.used=set()
    def act(self,payload,base):
        s=payload['state'];row=to_row(payload);old=self.base.act(payload,base);self.age+=1;self.telemetry={}
        child=self.base.child;ct=getattr(getattr(child,'cover',None),'telemetry',{});excluded=set(ct.get('events',{}))
        for a,u in public(s).items():
            now=u['weapon_cooldown_loops'];prev=self.cd.get(a,now+8)
            if now>max(0.,prev-8)+.5:self.last_shot[a]=self.age
            self.cd[a]=now
            if u['health_lost_since_previous_decision']+u['shield_lost_since_previous_decision']>=12:excluded.add(a)
            elapsed=self.age-self.last_grant.get(a,-100);since=self.age-self.last_shot.get(a,-100)
            if elapsed<(7 if self.variant=='rare_retap' else 4):excluded.add(a)
            if a in self.used and since<(6 if self.variant=='rare_retap' else 4):excluded.add(a)
        op=fc.offer(row,old,'protected_shot',excluded)
        if not op:return old
        _,a,e,c,f=op
        if self.variant=='targeted_retap' and a in self.used and f['targeted']==0:return old
        self.used.add(a);self.last_grant[a]=self.age;out=old.copy();out[idx(a)]=c;self.telemetry={'actor':a,'target':e,'old':old[idx(a)],'new':c,'seen':len(self.used),'features':f};return out
