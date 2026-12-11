"""Shared per-action scorer. Replay labels only enter the fitting program."""
from math import dist,hypot
import json
from pathlib import Path
from candidate import LING,BANE,HYDRA,index
from dispatch import Router
HERE=Path(__file__).resolve().parent
MOVES={2:(0,1),3:(0,-1),4:(1,0),5:(-1,0)}
RANGE={LING:.9,BANE:1.05,HYDRA:6.0}
SZ={LING:35,BANE:30,HYDRA:90}
SPEED={LING:1.477,HYDRA:1.125,BANE:1.25}

def feats(rows,a,act):
    step,allies,foes=rows;unit=allies[a];kind,p,h,cd=unit;team=[u[1] for u in allies.values()]
    cen=[sum(v[j] for v in team)/len(team) for j in (0,1)]
    dd=MOVES.get(act,(0,0));q=(p[0]+dd[0]*SPEED[kind],p[1]+dd[1]*SPEED[kind])
    e='e'+str(act-6) if act>=6 else None
    if e not in foes:e=min(foes,key=lambda k:dist(q,foes[k][1])) if foes else None
    f=foes.get(e);enemy=f[0] if f else 0;ep=f[1] if f else [16,16]
    nearest=lambda point:min((dist(point,v[1]) for v in foes.values()),default=24)
    margin=lambda point:min((dist(point,v[1])-RANGE[v[0]] for v in foes.values()),default=20)
    risks=lambda point:sum(dist(point,v[1])<=RANGE[v[0]]+.2 for v in foes.values())
    buddies=[v for b,v in allies.items() if b!=a];helpers=sum(dist(ep,v[1])<=RANGE[v[0]]+.5 for v in buddies) if f else 0
    count_kind=lambda vals,t:sum(v[0]==t for v in vals)
    mt=foes.values();ut=allies.values()
    return [
        min(step,35),kind==LING,kind==HYDRA,kind==BANE,h/SZ[kind],cd,min(4,h/12),len(allies),len(foes),
        count_kind(ut,BANE),count_kind(ut,HYDRA),count_kind(mt,BANE),count_kind(mt,HYDRA),
        max(dist(aa,bb) for aa in team for bb in team),dist(p,cen),nearest(p),margin(p),risks(p),
        int(act==1),int(act>=6),int(2<=act<=5),enemy==BANE,enemy==HYDRA,enemy==LING,(f[2] if f else 100),dist(p,ep),
        helpers, sum(dist(ep,v[1])<2.4 for v in mt) if f else 0, int(cd<=8),
        dist(q,ep)-dist(p,ep),nearest(q)-nearest(p),margin(q)-margin(p),risks(q)-risks(p),
        dist(q,cen)-dist(p,cen),min(q[0],32-q[0],q[1],32-q[1]),min((dist(q,v[1]) for v in buddies),default=15),
        sum(v[2] for v in ut),sum(v[2] for v in mt),sum(dist(q,v[1])<3.3 for v in buddies),int(enemy!=0 and dist(q,ep)<=RANGE[kind]),
        int(f is not None and f[2]<= (12 if kind==HYDRA else 5 if kind==LING else 35)),sum(v[2] for v in mt if dist(q,v[1])<5.9)
    ]

def predict(f,trees):
    ans=0
    for feat,thr,left,right,val in trees:
        i=0
        while left[i]!=-1:i=left[i] if f[feat[i]]<=thr[i] else right[i]
        ans+=val[i]
    return ans/len(trees)

class Policy:
    needs_base=False
    def __init__(self,arm):
        self.variant=arm;self.base=Router('tree1')
        self.trees=json.loads((HERE/'value_model.json').read_text())['trees']
    def act(self,s,old):
        original,log=self.base.act(s,old)
        slim=lambda u:[u['unit_type_id'],u['position'],u['health'],u.get('weapon_cooldown_loops')]
        al={a:slim(v) for a,v in s['allies'].items() if v['alive']};en={e:slim(v) for e,v in s['visible_enemies'].items()}
        rows=[200-s['steps_remaining'],al,en]; opts=[]
        if self.variant=='value_end' and len(al)>3:return original,log
        if not en:return original,log
        for a,u in al.items():
            i=index(a);base=original[i]; orders=[1,*[int(k) for k in s['movement_candidates'][a]],*[6+index(e) for e,r in s['relations'][a].items() if r['smac_attack_available']]]
            if self.variant=='value_attack' and base<6:continue
            if self.variant=='value_attack':orders=[v for v in orders if v>=6]
            if self.variant=='value_direct' and (u[0]!=HYDRA or min(dist(u[1],f[1]) for f in en.values())>5.5):continue
            vals={v:predict(feats(rows,a,v),self.trees) for v in orders}
            k=max(vals,key=vals.get);margin=vals[k]-vals[base]
            if margin>.145 if self.variant=='value_safe' else margin>.055:
                opts.append((margin,i,k))
        out=original.copy();n=2 if self.variant=='value_all' else 1
        for _,i,k in sorted(opts,reverse=True)[:n]:out[i]=k
        log['learned_override']=[(i,k) for _,i,k in sorted(opts,reverse=True)[:n]]
        return out,log
