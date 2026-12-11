"""Natural weapon range option for ranged units, guarded by cooldown and existing salvos."""
from pathlib import Path
import sys,math
sys.path.insert(0,str(Path(__file__).resolve().parent))
import giant,stance
class TeamPolicy:
    def __init__(self,variant):
        self.base=giant.Incumbent();self.variant=variant;self.last={};self.telemetry={}
    def act(self,payload,base_actions):
        s=payload['state'];order=self.base.act(payload,base_actions)
        foes=s['visible_enemies'];live={a:u for a,u in s['allies'].items() if u['alive']}
        out=order.copy()
        for a,u in live.items():
            if not foes:break
            i=giant.idx(a);kind=u['unit_type_id'];rel=s['relations'][a];cd=u['weapon_cooldown_loops']
            if kind==73 or cd>8:continue
            hit=[e for e in foes if rel[e]['in_weapon_range']]
            legal=[e for e in hit if rel[e]['smac_attack_available']]
            old='e'+str(order[i]-6) if order[i]>=6 else None
            if self.variant=='late_natural' and len(live)>3:continue
            if self.variant=='solo_natural' and any(b!=a and any(s['relations'][b][e]['smac_attack_available'] for e in hit) for b in live):continue
            if old in legal and giant.hp(foes[old])<=35:continue
            if self.variant=='edge_natural' and legal:continue
            if self.variant=='preserve_focus' and old in legal and any(b!=a and order[giant.idx(b)]==order[i] and live[b]['weapon_cooldown_loops']<=8 for b in live):continue
            if self.variant=='stand_col' and kind!=4:continue
            if hit:
                out[i]=1
            elif not legal and cd<=4:
                for e,q in foes.items():
                    if e not in self.last:continue
                    rng=rel[e]['native_weapon_range']
                    if rng is None:continue
                    delta=math.dist(u['position'],self.last[e])-rel[e]['distance']
                    if delta>.25 and rel[e]['distance']-rng-u['radius']-q['radius']<min(1.55,.95*delta):
                        out[i]=1;break
        self.last={e:u['position'] for e,u in foes.items()};self.telemetry={'base':order}
        return out
