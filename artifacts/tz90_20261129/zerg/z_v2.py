"""G-6 Zerg: mixed opening, Baneling snipe and joint public-state MPC."""
from pathlib import Path
import sys
import math
ROOT=Path('/home/ubuntu/yunpan/RSI-STAR')
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from artifacts.protoss95_glm_20261125.rl_v3.fm_runtime import ForwardModel,legal_mask,validate_actions
sys.path.insert(0,str(Path(__file__).parent))
from z_v1 import CleanZergBase,EnemyTracker,old_dispatch,old_forecast


def parse(variant):
    cfg=dict(base='hybrid_open',fm='on',fm_len=64,fm_moves=3,fm_thr=4.,fm_joint=1,beam=3)
    for field in variant.split(','):
        if not field:continue
        k,v=field.split('=',1)
        if k not in cfg:raise ValueError('unknown z_v2 parameter: '+k)
        cfg[k]=int(v) if k in ('fm_len','fm_moves','fm_joint','beam') else float(v) if k=='fm_thr' else v
    if cfg['base'] not in ('hybrid_open','tree1','incumbent') or cfg['fm'] not in ('off','on'):raise ValueError('invalid z_v2 mode')
    return cfg


class ZergPolicy:
    needs_base=False
    def __init__(self,variant=''):
        self.cfg=parse(variant);self.base=None;self.tracker=EnemyTracker();self.clean=CleanZergBase()
        self.fm=ForwardModel('zerg',length=self.cfg['fm_len'],passes=self.cfg['fm_moves'],threshold=self.cfg['fm_thr'],joint=self.cfg['fm_joint'],beam=self.cfg['beam']) if self.cfg['fm']=='on' else None
        self.telemetry={}
    def act(self,s,base=None):
        self.tracker.update(s)
        if self.base is None:
            if self.cfg['base']=='incumbent':self.base=old_forecast.Policy('forecast')
            elif self.cfg['base']=='tree1':self.base=old_dispatch.Router('tree1')
            else:
                pts=[u['position'] for u in s['allies'].values() if u['alive']]
                spread=max((math.dist(a,b) for a in pts for b in pts),default=0)>6
                if spread:self.base=self.clean
                else:
                    from policy import make_policy as old_policy
                    self.base=old_policy('hydra')
        if self.base is self.clean:acts,mode=self.clean.act(s,self.tracker)
        else:acts,mode=self.base.act(s,base)
        acts=list(acts)
        if self.cfg['base']=='hybrid_open':
            # Whole ready Hydra group snipes a reachable approaching Baneling.
            banes=[(e,v) for e,v in s['visible_enemies'].items() if v['unit_type_id']==9]
            for k,u in s['allies'].items():
                if not u['alive'] or u['unit_type_id']!=107 or (u.get('weapon_cooldown_loops') or 0)>3:continue
                options=[e for e,v in banes if s['relations'][k][e]['smac_attack_available'] and math.dist(u['position'],v['position'])<=6.25]
                if options:acts[int(k[1:])]=6+int(min(options,key=lambda e:(s['visible_enemies'][e]['health'],math.dist(u['position'],s['visible_enemies'][e]['position'])))[1:])
        validate_actions(acts,legal_mask(s))
        if self.fm and s['visible_enemies']:
            acts,self.telemetry=self.fm.choose(s,[acts]);mode='z_v2_fm'
        return acts,mode


def make_policy(variant=''):return ZergPolicy(variant)
