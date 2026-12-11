"""G-6 Terran, comma-separated registry arm. All-off is frozen incumbent exactly."""
from pathlib import Path
import sys
import math
ROOT=Path('/home/ubuntu/yunpan/RSI-STAR')
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from artifacts.protoss95_glm_20261125.rl_v3.fm_runtime import ForwardModel,legal_mask,validate_actions
sys.path.insert(0,str(Path(__file__).parent))
from t_v1 import TerranPolicy as Previous


def parse(variant):
    cfg=dict(medfix='off',spreadfix='off',fm='off',fm_len=64,fm_moves=2,fm_thr=12.,fm_joint=1)
    for field in variant.split(','):
        if not field:continue
        k,v=field.split('=',1)
        if k not in cfg:raise ValueError('unknown t_v2 parameter: '+k)
        cfg[k]=int(v) if k in ('fm_len','fm_moves','fm_joint') else float(v) if k=='fm_thr' else v
    if cfg['medfix'] not in ('off','spread','conflict_only','all') or cfg['spreadfix'] not in ('off','intercept') or cfg['fm'] not in ('off','on'):raise ValueError('invalid t_v2 mode')
    return cfg


class TerranPolicy:
    needs_base=True
    def __init__(self,variant=''):
        self.cfg=parse(variant);self.inner=Previous('medfix=off,spreadfix='+self.cfg['spreadfix']+',fm=off')
        self.fm=ForwardModel('terran',length=self.cfg['fm_len'],passes=self.cfg['fm_moves'],threshold=self.cfg['fm_thr'],joint=self.cfg['fm_joint']) if self.cfg['fm']=='on' else None
        self.telemetry={}
    def medfix(self,s,orders):
        mode=self.cfg['medfix'];acts=list(orders)
        if mode=='off':return acts
        spread=self.inner.is_spread
        if mode=='spread' and not spread:return acts
        if mode=='all' or (spread and mode in ('spread','conflict_only')):return self.inner._apply_medfix(s,acts)
        # Concentrated conflict_only: leave single Medivac/battery_focus untouched.
        meds=[k for k,u in s['allies'].items() if u['alive'] and u['unit_type_id']==54]
        if len(meds)<2:return acts
        reserved={};conflicts=[]
        for m in sorted(meds):
            a=acts[int(m[1:])];target=s.get('heal_candidates',{}).get(m,{}).get(str(a),{}).get('target')
            if target is None:continue
            if target in reserved:conflicts.append(m)
            else:reserved[target]=m
        for m in conflicts:
            candidates=s['heal_candidates'][m]
            choices=[(int(a),v['target']) for a,v in candidates.items() if v['target'] not in reserved]
            if choices:
                a,target=min(choices,key=lambda x:s['allies'][x[1]]['health']/s['allies'][x[1]]['max_health'])
                acts[int(m[1:])]=a;reserved[target]=m
            else:acts[int(m[1:])]=1  # duplicate is ineffective; do not move any nonconflicting medic
        return acts
    def act(self,state,base):
        acts,tag=self.inner.act(state,base);acts=self.medfix(state,acts)
        validate_actions(acts,legal_mask(state))
        if self.fm and state['visible_enemies']:
            acts,self.telemetry=self.fm.choose(state,[acts]);tag='t_v2_fm'
        return acts,tag


def make_policy(variant=''):return TerranPolicy(variant)
