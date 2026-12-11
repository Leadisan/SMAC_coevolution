"""Game-specific anti-Colossus teamwork conditioned on time to remove an active threat."""
from public import *
from itertools import combinations
import importlib.util
spec=importlib.util.spec_from_file_location('beam_geometry_old',ROOT/'artifacts/team_opt_20261119/beam_targets.py');beam=importlib.util.module_from_spec(spec);spec.loader.exec_module(beam)

class TeamPolicy:
    def __init__(self,variant):self.variant=variant;self.base=expanded_switch.TeamPolicy('expanded_switch');self.track=None
    def act(self,payload,base_actions):
        s=payload['state'];us=public(s);fo=s['visible_enemies'];old=self.base.act(payload,base_actions);orders=old.copy();row=to_row(payload);r=row['allies'];en=row['visible_enemies'];self.telemetry={'events':{}};opts=[]
        for e,v in fo.items():
            if v['unit_type_id']!=4:continue
            threatened=[a for a,u in us.items() if gap(en[e],r[a])<=.5]
            if not threatened:continue
            exposure=max((sum(beam.cross_beam(v['position'],us[a]['position'],us[b]['position']) for b in threatened if b!=a) for a in threatened),default=0.)
            elig=[a for a,u in us.items() if u['unit_type_id']!=4 and legal(row,a,e)]; shooters=[a for a in elig if us[a]['weapon_cooldown_loops']<=8]
            if not shooters:continue
            assigned=[a for a in elig if old[idx(a)]==6+idx(e)];cost=hp(v)/max(1,sum(damage(r[a],en[e]) for a in elig));
            # A nearly lost opposing unit still merits its own guaranteed last hit.
            reserve={}
            for a in elig:
                k=f'e{old[idx(a)]-6}'
                if k in fo and k!=e and legal(row,a,k):reserve[k]=sum(damage(r[b],en[k]) for b in us if old[idx(b)]==6+idx(k) and us[b]['weapon_cooldown_loops']<=8 and legal(row,b,k))
            delta=[a for a in shooters if old[idx(a)]!=6+idx(e) and not (f'e{old[idx(a)]-6}' in reserve and hp(fo[f'e{old[idx(a)]-6}'])<=reserve[f'e{old[idx(a)]-6}'])]
            if self.variant=='beam_alarm' and exposure<.28:continue
            if self.variant=='beam_cease' and len(threatened)<2:continue
            if self.variant=='beam_cease':max_grants=2;threshold=5.0
            elif self.variant=='beam_alarm':max_grants=2;threshold=7.0
            else:max_grants=3;threshold=3.2
            if cost>threshold or not delta:continue
            # Preserve explicit protective withdrawal if it is moving an actor who just took fire.
            delta=[a for a in delta if old[idx(a)] not in DELTA or us[a]['health_lost_since_previous_decision']+us[a]['shield_lost_since_previous_decision']<12]
            if not delta:continue
            delta.sort(key=lambda a:(us[a]['unit_type_id']!=74,us[a]['weapon_cooldown_loops'],idx(a)))
            opts.append((len(threatened)+exposure-cost*.45,e,delta[:max_grants],cost,exposure))
        if opts:
            _,e,actors,cost,exposure=max(opts,key=lambda v:v[0]);
            for a in actors:orders[idx(a)]=6+idx(e);self.telemetry['events'][a]=[old[idx(a)],6+idx(e),round(cost,2),round(exposure,2)]
        return orders
