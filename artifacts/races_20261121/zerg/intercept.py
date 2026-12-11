from branch import *
from aggro import Tracker
from value import predict
class Policy:
    needs_base=False
    def __init__(self,arm):
        self.arm=arm;self.base=Forecast('forecast');self.tr=Tracker();self.models=json.loads((HERE/'aggro_model.json').read_text())['trees'];self.age=0
    def act(self,s,old):
        out,log=self.base.act(s,old);self.age+=1
        al={a:[typ(v),xy(v),v['health'],v['weapon_cooldown_loops'],v['max_health']] for a,v in s['allies'].items() if v['alive']};en={e:[typ(v),xy(v),v['health'],None] for e,v in s['visible_enemies'].items()}
        pred={e:{a:predict(self.tr.vector(e,self.age,a,al,en),self.models) for a in al} for e,v in en.items() if v[0]==BANE}
        for e,dd in pred.items():
            for a,v in dd.items():self.tr.score[(a,e)]=v
        self.tr.after(al,en)
        if not pred or len(al)<2:return out,log
        for e,score in pred.items():
            bane=en[e];p=bane[1];a=max(score,key=score.get);dest=al[a][1]
            d=dist(dest,p);vec=vector(p,dest,min(2.5,d));friends=[b for b in al if b!=a]
            threat=sum(dist(al[b][1],dest)<3.2 for b in friends)
            if d>8.0:continue
            # When an immediate legal volley can clear the Baneling from outside the burst, allocate only the needed shooters.
            snipers=sorted((s['relations'][b][e]['distance'],b) for b,u in al.items() if u[0]==HYDRA and u[3]<=6 and s['relations'][b][e]['smac_attack_available'])
            safe=sum(dist(p,v[1])<=2.45 for v in al.values())
            if self.arm!='screen_only' and len(snipers)*12>=bane[2] and safe<=(1 if threat else 0):
                for _,b in snipers[:int((bane[2]+11.999)//12)]:out[index(b)]=attack(e)
                log['bane_screen']=['ranged',e];break
            if not threat and self.arm!='screen_any':continue
            others=[(dist(pos[1],vec),b) for b,pos in al.items() if pos[0]==LING or self.arm=='screen_any' and pos[0]==BANE]
            if not others:continue
            _,front=min(others);pu=al[front][1];fwd=vector(p,dest,min(d*.6,2.5))
            if dist(p,pu)>5.6 or dist(pu,fwd)>3.9:continue
            nearby=[b for b in al if b!=front and dist(p,al[b][1])<3.15]
            if len(nearby)>1 and self.arm!='screen_any':continue
            if s['relations'][front][e]['smac_attack_available']:out[index(front)]=attack(e)
            else:out[index(front)]=toward(s,front,fwd)
            diverted=[]
            for b in friends+[a]:
                u=al[b]
                if b==front or u[0]==BANE or dist(u[1],p)>5.2:continue
                if u[0]==HYDRA and u[3]<=4 and not nearby and d>3.2:continue
                quality=lambda q:min(dist(q,p),dist(q,fwd))+.25*dist(q,pu)
                curr=quality(u[1]);paths=[(quality(q),j) for j,q in dirs(s,b).items()]
                best=max(paths,default=None)
                if best and best[0]>curr+.15:out[index(b)]=best[1];diverted.append(b)
            log['bane_screen']=['intercept',e,front,diverted];break
        return out,log
