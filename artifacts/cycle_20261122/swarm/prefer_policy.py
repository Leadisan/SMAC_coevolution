"""Consult a three-seed ranking only when all fits prefer the same executable change."""
from world_features import HERE,np,frame,encode
from swarm_policy import Controller as Joint
from candidate import index
class Controller:
    needs_base=False
    def __init__(self,arm):
        prefix='fresh_' if arm.startswith('fresh_prefer_') else ''
        self.mode=arm.removeprefix(prefix+'prefer_');self.hyp=Joint('joint_focus')
        self.weights=[]
        for seed in (37,211,907):
            w=np.load(HERE/f'{prefix}prefer_{seed}.npz')
            self.weights.append([(w[f'w{i}'],w[f'b{i}']) for i in range(3)])
        self.last=None;self.uses=0;self.age=0
    def act(self,s,_):
        out,log=self.hyp.act(s,None)
        base=log.get('old',out) if isinstance(log,dict) else out
        u={a:v for a,v in s['allies'].items() if v['alive']};e=s['visible_enemies'];self.age+=1
        state=frame(u,e);prev=state if self.last is None else self.last;self.last=state
        if not e or (self.mode=='end' and len(u)>3) or self.uses and self.mode=='once':return base,log
        if min(z['distance'] for a in u for z in s['relations'][a].values())>7.8:return base,log
        inc=tuple(base);options={inc,tuple(out)}
        if self.mode!='team':
            for a,v in u.items():
                ids=[1,*map(int,s['movement_candidates'][a]),*(6+index(k) for k,r in s['relations'][a].items() if r['smac_attack_available'])]
                for j in ids:
                    act=list(inc);act[index(a)]=j;options.add(tuple(act))
        if len(options)==1:return base,log
        choices=[inc]+sorted(options-{inc});n=len(choices)
        x=encode(np.broadcast_to(state,(n,10,6)),np.broadcast_to(prev,(n,10,6)),np.array(choices));live=np.any(x,axis=-1,keepdims=True)
        scores=[]
        for weights in self.weights:
            (w,b),(w2,b2),(w3,b3)=weights
            row=np.maximum(x@w+b,0)*live;u1=row[:,:5];v1=row[:,5:]
            pooled=np.concatenate([u1.mean(1),u1.max(1),v1.mean(1),v1.max(1)],axis=1)
            logits=(np.maximum(pooled@w2+b2,0)@w3+b3).ravel()
            scores.append(logits-logits[0])
        scores=np.asarray(scores);lower=scores.min(0);best=int(np.argmax(lower))
        if lower[best]<.12:return base,log
        self.uses+=1
        return list(choices[best]),dict(inc=base,rank=float(lower[best]),age=self.age)
