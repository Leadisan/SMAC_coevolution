"""One matched opportunity for GLM r002: shoot before a non-improving move with actual support."""
from champ import TeamPolicy as Champion
from policy1 import idx,dist,damage,attack,endpoints
from track_features import PublicTracker
from pathlib import Path
import json,math
class TeamPolicy:
    def __init__(self):
        self.base=Champion();self.tracker=PublicTracker();self.choice='now';self.bound=None;self.closed=False;self.t=0
        self.weights=json.loads((Path(__file__).resolve().parents[2]/'races_20261121/terran/tracker_model.json').read_text())['weights']
    def act(self,s,defaults):
        cmds,mode=self.base.act(s,defaults);self.t+=1
        if self.closed:return cmds,mode
        own={a:u for a,u in s['allies'].items() if u['alive']};f={e:u for e,u in s['visible_enemies'].items() if u['unit_type_id']!=54};g={a:u for a,u in own.items() if u['unit_type_id']!=54}
        compact=lambda d:{k:[v['unit_type_id'],v['position'],v['health']] for k,v in d.items()}
        features=self.tracker.observe(compact(own),compact(f))
        if len(own)==len(g) or len(g)<2 or not f:
            if self.bound:self.closed=True
            return cmds,mode
        prob={a:0 for a in g}
        for e,fs in features.items():
            scores={a:sum(w*x for w,x in zip(self.weights,v)) for a,v in fs.items()};mx=max(scores.values());ex={a:math.exp(v-mx) for a,v in scores.items()};den=sum(ex.values())
            for a in prob:
                if s['relations'][a][e]['distance']<8.5:prob[a]+=ex.get(a,0)/den
        candidates=[]
        for a,u in g.items():
            i=idx(a);move=cmds[i];targets=[e for e in f if s['relations'][a][e]['smac_attack_available']]
            if move not in (2,3,4,5) or u['weapon_cooldown_loops']>6 or not targets or prob[a]>1.05:continue
            if u['health_lost_since_previous_decision']>0:continue
            pt=dict(endpoints(s,a)).get(move)
            if not pt:continue
            for e in targets:
                ally_support=any(b!=a and s['relations'][b][e]['in_weapon_range'] and w['weapon_cooldown_loops']<=8 for b,w in g.items())
                if not ally_support:continue
                def windows(q):return sum(dist(q,z['position'])<=(5 if u['unit_type_id']==48 else 6)+u['radius']+z['radius'] for z in f.values())
                if windows(pt)>windows(u['position']):continue
                candidates.append((f[e]['health']/damage(u,f[e]),a,e))
        if self.bound:
            a,e=self.bound;self.closed=True
            if any(u==a and v==e for _,u,v in candidates):
                cmds[idx(a)]=attack(e);return cmds,'matrix_delayed_'+a+'_'+e
            return cmds,'matrix_delayed_not_eligible'
        if not candidates:return cmds,mode
        _,a,e=min(candidates)
        if self.choice=='later':
            self.bound=(a,e);return cmds,'matrix_wait_'+a+'_'+e
        self.closed=True;cmds[idx(a)]=attack(e);return cmds,'matrix_now_'+a+'_'+e
