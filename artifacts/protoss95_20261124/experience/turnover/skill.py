"""Alter a visible pursuer's next-nearest game unit before a threatened ally is lost."""
from importlib.util import module_from_spec,spec_from_file_location
from pathlib import Path
from math import dist
import json,sys,itertools

HERE=Path(__file__).resolve().parent
H=HERE.parents[1]
sys.path.insert(0,str(H/'trials'))
def load(name,path):
    spec=spec_from_file_location(name,path);module=module_from_spec(spec);spec.loader.exec_module(module);return module
clock=load('turnover_safe_clock',H/'trials/clock/policy.py')
choice=load('nearest_turnover_public',HERE.parent/'conditional/choices.py')
hp,gap,ix=choice.hp,choice.gap,choice.ix
V={4:1.125,73:1.125,74:1.4765625}
DIR={2:(0,1),3:(0,-1),4:(1,0),5:(-1,0)}
ARMS=['control','inward','outward','paired','sustain']
def frac(u):return hp(u)/choice.MAX_HP[u[0]]
def shot(e,u):return (16 if e[0]==73 else 30 if e[0]==4 and u[0]==73 else 20 if e[0]==4 else 13 if u[0]==73 else 18)-(u[3]<=0)*(2 if e[0] in (73,4) else 1)
def commands(f,a):
    u=f['allies'][a];p=u[1];points=[(None,p)]
    for cmd,(x,y) in DIR.items():
        if f['masks'][ix(a)][cmd]:
            points.append((cmd,(p[0]+x*V[u[0]],p[1]+y*V[u[0]])))
    return points
def best_moves(f,subj,e,w,h,mode):
    us=f['allies'];fs=f['visible_enemies']
    if any(k not in us for k in (subj,w,h)) or e not in fs:return None
    q=fs[e][1];pw=us[w][1];ph=us[h][1]
    original=dist(pw,q)-dist(ph,q)
    others=[dist(v[1],q) for k,v in us.items() if k not in (subj,w,h)]
    def value(cw,a,ch,b):
        new_margin=min([dist(a,q)]+others)-dist(b,q);delta=new_margin-original
        if delta<=.18:return -100.,0
        crowd=sum(max(0,choice.RADIUS[us[h][0]]+choice.RADIUS[v[0]]-dist(b,v[1])) for k,v in us.items() if k not in (w,h))
        risk=sum(dist(b,v[1])<=choice.RANGE[v[0]]+choice.RADIUS[v[0]]+choice.RADIUS[us[h][0]]+.05 for v in fs.values())
        return min(1.,new_margin)-.18*crowd-.06*risk-.015*((cw is not None)+(ch is not None)),delta
    wa=commands(f,w) if mode in ('outward','paired','sustain') else [(None,pw)]
    ha=commands(f,h) if mode in ('inward','paired','sustain') else [(None,ph)]
    picks=[]
    for (cw,a),(ch,b) in itertools.product(wa,ha):
        if cw is None and ch is None:continue
        if cw and dist(a,q)<=dist(pw,q)+.1:continue
        if ch and dist(b,q)>=dist(ph,q)-.1:continue
        val,gain=value(cw,a,ch,b)
        if val<=-90:continue
        picks.append((val,gain,-(cw or 0),-(ch or 0),cw,ch))
    if not picks:return None
    val,gain,_,_,cw,ch=max(picks,key=lambda x:x[:4])
    return {k:v for k,v in ((w,cw),(h,ch)) if v is not None},round(gain,3)
def bind(f):
    us,fs=f['allies'],f['visible_enemies']
    if len(us)<3 or not fs:return None
    risks=[]
    for k,u in us.items():
        near=[e for e,v in fs.items() if gap(v,u)<.5]
        if not near:continue
        power=sum(shot(fs[e],u) for e in near);ratio=hp(u)/power
        if ratio>2.25 or frac(u)>.47:continue
        for e in sorted(near):
            foe=fs[e];order=sorted([a for a in us if a!=k],key=lambda a:(dist(foe[1],us[a][1]),a))
            w=order[0]
            if frac(us[w])>.87:continue
            for h in order[1:]:
                margin=dist(foe[1],us[h][1])-dist(foe[1],us[w][1]);benefit=frac(us[h])-frac(us[w])
                if margin>3 or benefit<.16:continue
                move=best_moves(f,k,e,w,h,'paired')
                if move is None:continue
                score=benefit-.12*margin-.15*ratio-.03*max(0,gap(foe,u))
                risks.append((score,k,e,w,h,ratio,margin,len(near),benefit))
    if not risks:return None
    _,k,e,w,h,ratio,margin,nth,benefit=max(risks,key=lambda x:x[:5])
    features={'stage':f['step'],'alive':len(us),'foes':len(fs),'hits_to_loss':round(ratio,2),'threats':nth,
              'weak_hp':round(frac(us[w]),2),'spare_advantage':round(benefit,2),'entry_distance':round(margin,2),
              'nearest_victim':int(all(dist(fs[e][1],us[k][1])<=dist(fs[e][1],u[1])+.05 for u in us.values())),
              'weak_cooling':int(us[w][4]>8),'helper_cooling':int(us[h][4]>8),
              'weak_shot':int(f['actions'][ix(w)]>=6),'helper_shot':int(f['actions'][ix(h)]>=6),'enemy_melee':int(fs[e][0]==73)}
    return dict(step=f['step'],vulnerable=k,enemy=e,next=w,spare=h,features=features)
def act_bound(f,b,mode):
    if mode=='control':return {}
    k,e,w,h=[b[n] for n in ('vulnerable','enemy','next','spare')]
    if not all(a in f['allies'] for a in (k,w,h)) or e not in f['visible_enemies']:return {}
    if gap(f['visible_enemies'][e],f['allies'][k])>1.:return {}
    if f['step']>b['step']:
        if mode!='sustain' or f['step']>b['step']+2:return {}
        p=f['visible_enemies'][e][1]
        if dist(p,f['allies'][h][1])+.3 < dist(p,f['allies'][w][1]):return {}
    out=best_moves(f,k,e,w,h,mode)
    return out[0] if out else {}
def compact(s,orders,step):
    f=choice.compact(s,orders,step)
    for group in ('allies','visible_enemies'):
        for k,u in f[group].items():
            u[1]=[round(p,3) for p in u[1]]
            for i in range(2,5):
                if u[i] is not None:u[i]=round(u[i],3)
    for a in f['allies']:
        for v in s['movement_candidates'][a]:
            if int(v) in DIR:f['masks'][ix(a)][int(v)]=True
    return f
class TeamPolicy:
    def __init__(self,variant):
        self.original=clock.TeamPolicy('shot_history_safe')
        self.step=0;self.bound=None;self.mode=variant;self.active=variant
        self.tree=json.loads((HERE/'tree.json').read_text()) if variant=='turnover_tree' else None
        self.telemetry={}
    def act(self,payload,base):
        self.step+=1;out=self.original.act(payload,base)
        if self.bound is not None and self.step>self.bound['step']+2:
            self.telemetry={};return out
        f=compact(payload['state'],out,self.step)
        if self.bound is None:
            self.bound=bind(f)
            if self.bound is None:self.telemetry={};return out
            self.active=choice.choose(self.tree,self.bound['features']) if self.tree else self.mode
        changes=act_bound(f,self.bound,self.active);self.telemetry={'binding':self.bound,'selected':self.active,'orders':changes}
        if changes:
            out=out.copy()
            for a,v in changes.items():out[ix(a)]=v
        return out
