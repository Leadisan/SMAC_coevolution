from cycle_policy import *
from value import feats
import json
from pathlib import Path
class Hands:
    needs_base=False
    def __init__(self,name):self.base=Old('forecast');self.name=name;self.age=0
    def act(self,s,old):
        base,lg=self.base.act(s,old);self.age+=1;pool=choices(s,base,self.age)
        z=next((p for p in pool if p[0]==self.name[6:]),None)
        if z:lg['speciality']=z[0];return z[1],lg
        return base,lg
def thin(u):return [typ(u),xy(u),u['health'],u.get('weapon_cooldown_loops')]
def choices(s,base,t):
    al={a:u for a,u in s['allies'].items() if u['alive']};en=s['visible_enemies'];r=s['relations'];pool={}
    if not en:return []
    def add(n,z):
        z=tuple(z)
        if z==tuple(base) or z in pool:return
        pool[z]=n
    def one(n,a,k):v=base.copy();v[index(a)]=k;add(n,v)
    agents=sorted(al,key=lambda a:(al[a]['health']/al[a]['max_health'],a))
    globalf={}
    for e,w in en.items():
        reachable=[a for a,u in al.items() if r[a][e]['smac_attack_available']]
        timely=sum(DAMAGE[typ(al[a])]*int(al[a]['weapon_cooldown_loops']<=7) for a in reachable)
        pressure=sum(r[a][e]['in_enemy_weapon_range'] is True for a in al)
        gap=min(max(0,r[a][e]['distance']-RADIUS[typ(u)]) for a,u in al.items())
        globalf[e]=w['health']/max(5,timely+4*len(reachable))+.25*gap-.35*pressure
    focus=min(globalf,key=globalf.get)
    rr=base.copy();squad=base.copy();patience=base.copy();physical=base.copy();fire=base.copy()
    for a in agents:
        u=al[a];j=index(a);k=typ(u);pos=xy(u);cd=u['weapon_cooldown_loops'];rel=r[a];legal=[e for e in en if rel[e]['smac_attack_available']];near=min(en,key=lambda f:rel[f]['distance']);d=rel[near]['distance'];phys=[e for e in en if rel[e]['in_weapon_range'] is True];opts=dirs(s,a)
        if legal:
            best=min(legal,key=lambda e:globalf[e]);rr[j]=attack(best);fire[j]=attack(min(legal,key=lambda e:en[e]['health']+.9*rel[e]['distance']))
            for f in [best,near]:
                if f in legal:one('single_focus',a,attack(f))
        if rel[focus]['smac_attack_available']:squad[j]=attack(focus)
        elif d<8 and base[j] in (1,2,3,4,5):squad[j]=toward(s,a,xy(en[focus]))
        if k==HYDRA and not legal and d<7.5:
            physical[j]=1;one('hydra_acquire',a,1)
            one('hydra_gap',a,toward(s,a,xy(en[near])))
        if k==LING and not legal and d<5.9:
            patience[j]=1;one('ling_native',a,1);one('ling_close',a,toward(s,a,xy(en[near])))
        if k==BANE:
            def explos(e):return sum(min(v['health'],35)*max(0,1-dist(xy(en[e]),xy(v))/3) for f,v in en.items())/(1+.15*rel[e]['distance'])
            f=max(en,key=explos)
            one('bane_cluster',a,attack(f) if f in legal else toward(s,a,xy(en[f])))
            one('bane_front',a,attack(near) if near in legal else toward(s,a,xy(en[near])))
        if k!=BANE and opts and d<7:
            danger=lambda q:min(dist(q,xy(w))-RADIUS[typ(w)] for w in en.values())
            step=max(opts,key=lambda k:danger(opts[k]))
            if danger(opts[step])>danger(pos)+.1:one('cooldown_move' if cd>6 else 'evade_fresh',a,step)
        if opts and d<8 and k!=BANE:
            tang=max(opts,key=lambda h:min((dist(opts[h],xy(w)) for b,w in al.items() if a!=b),default=0)-.35*dist(opts[h],xy(en[near])))
            one('unjam',a,tang)
    add('joint_focus',rr);add('joint_contact',squad);add('two_fire',fire);add('hydra_hold',physical);add('ling_acquire',patience)
    if len(al)>=2:
        for e in en:
            attackers=[a for a in agents if r[a][e]['smac_attack_available']]
            if len(attackers)>=2:
                q=base.copy()
                for a in attackers[:2]:q[index(a)]=attack(e)
                add('pair_kill',q)
        # Decoy plus direct support as one bound action, rather than independently changed roles.
        for a in agents[:2]:
            ch=min(en,key=lambda f:r[a][f]['distance']-RADIUS[typ(en[f])]);support=[b for b in agents if b!=a and r[b][ch]['smac_attack_available']]
            if not support or r[a][ch]['distance']>RADIUS[typ(en[ch])]+2:continue
            opts=dirs(s,a)
            if not opts:continue
            q=base.copy();q[index(a)]=max(opts,key=lambda k:dist(opts[k],xy(en[ch])));q[index(support[0])]=attack(ch);add('cover_exit',q)
    return [(tag,list(q))for q,tag in pool.items()]
def joint_features(s,base,moves,t):
    al={a:thin(u) for a,u in s['allies'].items() if u['alive']};en={e:thin(u) for e,u in s['visible_enemies'].items()};rows=(t,al,en)
    delta=[];gg=[];all_f=[]
    for a in al:
        i=index(a);fm=feats(rows,a,moves[i]);fb=feats(rows,a,base[i]);all_f.append((al[a][0],fm,fb,moves[i]!=base[i]))
    key=[0,4,5,7,8,9,10,11,12,13,15,16,17,24,25,26,27,28,36,37]
    ctx=[sum(fm[j] for _,fm,fb,c in all_f)/len(all_f) for j in key]
    changed=[f for f in all_f if f[3]];one=max(changed,key=lambda z:z[1][4]) if changed else all_f[0]
    for j in range(len(one[1])):delta.append(sum(fm[j]-fb[j] for _,fm,fb,c in changed))
    for k in (LING,HYDRA,BANE):
        for j in (18,19,20,21,22,23,26,29,30,31,32,33,34,35,39,40):gg.append(sum(fm[j]-fb[j] for ty,fm,fb,c in changed if ty==k))
    def concentration(q):
       hits=[x for x in q if x>=6];return max((hits.count(x) for x in hits),default=0)
    return ctx+delta+gg+list(one[1])+[len(changed),concentration(moves),concentration(base)]
