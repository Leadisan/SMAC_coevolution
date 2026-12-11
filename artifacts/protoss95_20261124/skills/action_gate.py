"""Restrict the four-beat controller at a specific actor, timing, and target."""
import importlib.util
import json
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('protoss_four_beat_module',HERE/'policy.py')
forecast=importlib.util.module_from_spec(spec);spec.loader.exec_module(forecast)


def intervention_features(s,old,new):
    live={a:u for a,u in s['allies'].items() if u['alive']};foes=s['visible_enemies']
    diffs=[i for i in range(5) if old[i]!=new[i]]
    i=diffs[0];a='u'+str(i);u=live[a];orig=old[i];choice=new[i]
    legal=s['relations'][a]
    oldtarget='e'+str(orig-6) if orig>=6 else None
    shot=lambda e: legal[e]['smac_attack_available'] and legal[e]['in_weapon_range']
    return dict(actor_kind=u['unit_type_id'],survivors=len(live),visible=len(foes),changed=len(diffs),
                gun_ready=int(u['weapon_cooldown_loops']<=8),hp_frac=u['effective_health']/(u['max_health']+u['max_shield']),
                old_attack=int(orig>=6),old_in_range=int(oldtarget in foes and shot(oldtarget)),
                proposed_move=int(2<=choice<=5),proposed_attack=int(choice>=6),
                under_fire=int(u['health_lost_since_previous_decision']+u['shield_lost_since_previous_decision']>0),
                other_ready=sum(v['weapon_cooldown_loops']<=8 for k,v in live.items() if k!=a),
                danger=sum(row['in_enemy_weapon_range'] is True for row in legal.values()),
                next_shot=sum(shot(e) for e in foes),original_action=orig,new_action=choice)


class TeamPolicy:
    def __init__(self,variant):
        self.base=forecast.giant_cover_switch.TeamPolicy('giant_cover_switch')
        self.model=forecast.Option('forward_model')
        self.variant=variant;self.seen=False;self.telemetry={}
    def act(self,payload,base):
        old=self.base.act(payload,base);s=payload['state']
        if self.variant=='pulse_current' and self.seen:
            self.telemetry={};return old
        new=self.model.act(s,old)
        if new==old:
            self.telemetry={};return old
        f=intervention_features(s,old,new)
        accept=True
        if self.variant=='guarded_model':
            accept=not (f['actor_kind']==73 and f['old_attack'] and f['proposed_move'])
        elif self.variant=='ready_model':
            accept=not(f['old_in_range'] and f['gun_ready'] and f['proposed_move'])
        self.seen=True
        self.telemetry={'proposed':new,'features':f,'accepted':accept}
        return new if accept else old
