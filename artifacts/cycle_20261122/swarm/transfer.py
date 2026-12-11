"""Deploy frozen CEM skills on legal SMACv2 observations, then measure native transfer."""
import ctypes as c
import json
from collections import Counter
from swarm_policy import HERE,I,F,index,typ,HYDRA,LING,BANE
from forecast import Policy as Forecast
from coord import Policy as Tracker
lib=c.CDLL(str(HERE/'curriculum.so'))
lib.start_skill.argtypes=[c.POINTER(F),c.POINTER(F),c.POINTER(F)]
lib.start_skill.restype=None
lib.get_skill.argtypes=[c.POINTER(F),c.POINTER(F),c.POINTER(F),I,c.POINTER(I),c.POINTER(I),c.POINTER(I)]
lib.get_skill.restype=None
class Controller:
    needs_base=False
    def __init__(self,name):
        self.mode=name.removeprefix('evo_');self.params=[]
        for r in json.loads((HERE/'curriculum_weights.json').read_text()):
            if self.mode.isdigit() and str(r['seed'])!=self.mode:continue
            self.params.append((F*20)(*r['weights']))
        self.camps=[];self.targets={};self.prev={};self.tick=-1;self.base=Forecast('forecast')
    def act(self,s,unused):
        self.tick+=1
        live={a:u for a,u in s['allies'].items() if u['alive']};foes=s['visible_enemies'];base,log=self.base.act(s,unused)
        if not live:return base,log
        if foes:Tracker.targets_now(self,live,foes)
        raw=(F*50)();mask=(I*55)();tr=(I*5)(*([-1]*5))
        for off,units in ((0,live),(5,foes)):
            for k,v in units.items():
                i=index(k);x,y=v['position']
                raw[5*(off+i):5*(off+i+1)]=[x,y,v['health'],0 if off else v['weapon_cooldown_loops'],{HYDRA:2,LING:1,BANE:3}[typ(v)]]
                if off:tr[i]=index(self.targets[k]);continue
                for a in [1,*map(int,s['movement_candidates'][k]),*(6+index(e) for e,r in s['relations'][k].items() if r['smac_attack_available'])]:mask[11*i+a]=1
        if not self.camps:
            for par in self.params:
                camp=(F*3)();lib.start_skill(raw,par,camp);self.camps.append(camp)
        if self.mode=='end' and len(live)>3 or self.mode=='open' and self.tick>13:return base,log
        parts=[]
        for par,camp in zip(self.params,self.camps):
            out=(I*5)();lib.get_skill(raw,par,camp,self.tick,mask,tr,out);parts.append(list(out))
        result=[]
        for i,alts in enumerate(zip(*parts)):
            a,count=Counter(alts).most_common(1)[0]
            if self.mode=='shoot' and (a<6 or base[i]<6):a=base[i]
            if len(parts)>1 and count<2:a=base[i]
            result.append(a)
        return result,dict(raw_ensemble=parts,base=base,phase=self.mode)
