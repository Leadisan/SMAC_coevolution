"""When rejoining cannot take a ranged unit beyond immediate enemy reach, compare one shot before resuming."""
import importlib.util,math,json
from pathlib import Path
H=Path(__file__).resolve().parent
def mod(name):
    sp=importlib.util.spec_from_file_location('meetfire_'+name,H/(name+'.py'));m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);return m
contact=mod('contact_policy');fire=mod('fire_features');mt=mod('movement_estimate')
delta={2:(0,1),3:(0,-1),4:(1,0),5:(-1,0)}
def pos(u):return u[1]
def gap(p,u,v):return math.dist(p,pos(v))-fire.RANGE[u[0]]-fire.RAD[u[0]]-fire.RAD[v[0]]
def shot(u,v):
    return (30 if v[0]==73 else 20) if u[0]==4 else (13 if v[0]==73 else 18)
class TeamPolicy:
    def __init__(self,variant):
        self.ref=contact.TeamPolicy('glm_contact4');self.variant=variant;self.step=0;self.last=None
        self.tree=json.loads((H/'fire_tree.json').read_text())['tree'];self.telemetry={}
        self.used=set();self.binding={}
    def act(self,payload,base):
        s=payload['state'];orig=self.ref.act(payload,base);cmd=list(orig);self.step+=1;f=fire.prepare(s)
        us=f['allies'];foes=f['visible_enemies'];p=self.last;self.last=f;f['actions']=cmd;self.telemetry={'changed':{}}
        if self.step>18 or len(us)<5 or not foes:return cmd
        for a,u in us.items():
            i=int(a[1:])
            if a in self.binding:
                t=self.binding[a];previous=(p or f)['allies'].get(a,u)
                if u[4]>max(0.,previous[4]-8)+.4 or t not in foes:self.binding.pop(a)
                else:self.binding.pop(a)  # every offered unit returns to the primary plan after one decision
            if orig[i] not in delta or u[0]==73 or u[4]>7:continue
            if self.variant!='opening_repeated' and a in self.used:continue
            distances={e:math.dist(pos(v),pos(u)) for e,v in foes.items()};nearest=min(distances,key=distances.get)
            dx,dy=delta[orig[i]];step=mt.SPEED[u[0]];future=(pos(u)[0]+dx*step,pos(u)[1]+dy*step)
            risk=[e for e,v in foes.items() if gap(pos(v),v,u)<.25]
            retained=[e for e in risk if math.dist(pos(foes[e]),future)-fire.RANGE[foes[e][0]]-fire.RAD[u[0]]-fire.RAD[foes[e][0]]<.25]
            if self.variant!='opening_supported' and not retained:continue
            candidates=[]
            for e,v in foes.items():
                if gap(pos(u),u,v)>.15:continue
                rel=s['relations'][a][e];action=6+int(e[1:]) if rel['smac_attack_available'] else 1 if e==nearest else -1
                if action<0:continue
                fts=fire.features(p,f,a,action);prob=mt.predict(self.tree,fts)[0] if fts else 0.
                if prob<.65:continue
                ready=[k for k,w in us.items() if k!=a and w[0]!=73 and w[4]<=12 and gap(pos(w),w,v)<1.55]
                if self.variant in ('opening_supported','opening_confirm') and not ready:continue
                hp=sum(v[2:4]);priority=(int(e in retained),len(ready),-hp/shot(u,v), -distances[e])
                candidates.append((priority,e,action,prob,len(ready)))
            if not candidates:continue
            _,e,action,prob,number=max(candidates);cmd[i]=action;self.used.add(a);self.binding[a]=e
            self.telemetry['changed'][a]=dict(original=orig[i],action=action,target=e,remains_in_reach=retained,estimated_release=round(prob,3),ready_support=number)
        return cmd
