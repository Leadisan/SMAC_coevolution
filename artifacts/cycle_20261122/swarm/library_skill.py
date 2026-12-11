"""Run the reference tactical_v1 on the current bridge's public state and legal five-unit action menu."""
from pathlib import Path
import sys
from candidate import typ,index,BANE,HYDRA,LING
from forecast import Policy as Forecast
HERE=Path(__file__).resolve().parent
REFERENCE=HERE.parents[2]/'references/yszywj-SMAC_skills'
class Controller:
    needs_base=False
    def __init__(self,name):
        fixed=name.startswith('peerfix_')
        sys.path.insert(0,str(HERE/'peer_fix/skills' if fixed else REFERENCE/'skills'))
        from tactical_v1.skill_manager import SkillManager
        self.mode=name.split('_',1)[1];self.ref=Forecast('forecast');self.manager=SkillManager();self.t=0
    def act(self,s,_):
        original,prev=self.ref.act(s,None);self.t+=1
        al={a:v for a,v in s['allies'].items() if v['alive']};en=s['visible_enemies']
        if (self.mode=='end' and len(al)>3) or (self.mode=='burst' and not any(typ(v)==BANE for v in [*al.values(),*en.values()])):return original,prev
        legal={}
        for a in al:
            legal[a]=[1,*map(int,s['movement_candidates'][a]),*(6+index(e) for e,r in s['relations'][a].items() if r['smac_attack_available'])]
        state=dict(s,legal_actions=legal,n_enemies=5)
        use,detail=self.manager.step({'state':state},5)
        if self.mode=='burst':
            use=[(use[i] if ('u'+str(i)) in al and typ(al['u'+str(i)])==BANE else orig) for i,orig in enumerate(original)]
        self.manager.commit_final_actions(use)
        return use,dict(mode=self.mode,incumbent=original)
