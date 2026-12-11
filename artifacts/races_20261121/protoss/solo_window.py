"""One surviving ranged Protoss unit, visible foe: acquire, exchange, or recover shields."""
from pathlib import Path
import math,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from micro import previous,public,hp,idx,reach,dist,tools

class TeamPolicy:
    def __init__(self,variant):
        self.variant=variant;self.base=previous.TeamPolicy();self.recovery=0;self.spent=False
    def act(self,payload,base_actions):
        s=payload['state'];orders=self.base.act(payload,base_actions);live=public(s);foes=s['visible_enemies'];self.telemetry={'event':None}
        if len(live)!=1 or len(foes)!=1:return orders
        a,u=next(iter(live.items()));e,v=next(iter(foes.items()));
        if u['unit_type_id'] not in (4,74):return orders
        p=u['position'];q=v['position'];d=dist(p,q);my=reach(u,v);enemy=reach(v,u);cd=u['weapon_cooldown_loops'];old=orders[idx(a)]
        legal=tools.legal_shot(s,a,e);native=d<=my+.01;action=old;kind=None
        opts=list(tools.destinations(s,a))
        if self.variant=='solo_recover' and not self.spent:
            # In a prolonged disengagement both units can recharge; consider the
            # net recoverable differential, visibility and space for withdrawal.
            differential=(u['max_shield']-u['shield'])-(v['max_shield']-v['shield'])
            if self.recovery==0 and differential>35 and hp(u)<hp(v)+15 and d>enemy-.9 and hp(u)>27:self.recovery=42
            if self.recovery>0:
                self.recovery-=1
                if (self.recovery==0 or u['max_shield']-u['shield']<9):self.spent=True
                else:
                    def safe(x):return min(dist(x,q),enemy+3)+.35*min(4.,x[0],32-x[0],x[1],32-x[1])
                    options=[(safe(x),m) for m,x in opts]
                    if options and max(options)[0]>safe(p)+.02:action=max(options)[1];kind='recover'
        if kind is None:
            if cd<=8 and legal: action=6+idx(e);kind='scheduled_shot'
            elif cd<=8 and native: action=1;kind='native_acquire'
            elif cd<=8 and d<my+1.35 and v['unit_type_id']==u['unit_type_id'] and self.variant!='solo_space':action=1;kind='wait_for_contact'
            elif self.variant=='solo_space' and cd>9 and d<=enemy+.7:
                options=[(min(dist(x,q),my-.05),m) for m,x in opts if dist(x,q)<=my+.30];
                if options and max(options)[0]>d+.2:action=max(options)[1];kind='distance_on_cooldown'
        if old!=action:self.telemetry={'event':[a,e,kind,old,action,d,cd]}
        orders[idx(a)]=action;return orders
