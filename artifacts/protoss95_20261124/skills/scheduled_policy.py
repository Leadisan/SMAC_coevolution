"""Jointly estimate whether a release occurs and its resulting weapon phase after the current decision."""
from pathlib import Path
import importlib.util,json
from ctypes import CDLL,POINTER,c_double,c_int
H=Path(__file__).resolve().parent
def mod(name):
    sp=importlib.util.spec_from_file_location('scheduled_'+name,H/(name+'.py'));m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);return m
contact=mod('contact_policy');fire=mod('fire_features');movement=mod('movement_estimate')
class TeamPolicy(contact.TeamPolicy):
    def __init__(self,variant):
        super().__init__('glm_contact4');self.frame=None
        self.option.lib=CDLL(str(H/'scheduled_physics.so'));self.option.lib.select_protoss.argtypes=[POINTER(c_double),POINTER(c_int),POINTER(c_int),POINTER(c_int),c_int,POINTER(c_int),POINTER(c_double)]
        self.option.lib.set_observed_recovery.argtypes=[POINTER(c_int)];self.option.lib.set_first_beat.argtypes=[POINTER(c_double),POINTER(c_double)]
        self.option.mode={'scheduled_fire':33,'scheduled_confident':34,'scheduled_timer':35}[variant]
        self.firetree=json.loads((H/'fire_tree.json').read_text())['tree'];self.timer=json.loads((H/'fire_time.json').read_text())['tree']
    def act(self,payload,base):
        s=payload['state'];now=fire.prepare(s);prob=(c_double*55)(*[-1.]*55);clock=(c_double*55)()
        for a,u in now['allies'].items():
            i=int(a[1:]);init=max(0.,{73:19.2,74:29.92,4:24.}[u[0]]-8.+min(8.,u[4]))
            for cmd in [1]+[6+int(e[1:]) for e,r in s['relations'][a].items() if r['smac_attack_available']]:
                f=fire.features(self.frame,now,a,cmd)
                if f is None:continue
                j=i*11+cmd;prob[j]=movement.predict(self.firetree,f)[0];clock[j]=init+movement.predict(self.timer,f)[0]
        self.option.lib.set_first_beat(prob,clock)
        out=super().act(payload,base);now['actions']=out;self.frame=now
        self.telemetry['shooting']={a:[round(prob[int(a[1:])*11+out[int(a[1:])]],3),round(clock[int(a[1:])*11+out[int(a[1:])]],2)] for a in now['allies'] if out[int(a[1:])]==1 or out[int(a[1:])]>=6}
        return out
