"""Choose an executable SC2 change using three development-trained transition predictors."""
from itertools import product
import math
from world_features import np,frame,encode,HERE
from swarm_policy import Controller as Joint
from forecast import Policy as Original
from candidate import index,typ,HYDRA,LING,BANE
class Controller:
    needs_base=False
    def __init__(self,name):
        self.mode=name.removeprefix('world_');self.base=Original('forecast')
        self.joint=Joint('joint_focus') if self.mode in ('group','hybrid') else None
        self.weights=[]
        for seed in [37,211,907]:
            d=np.load(HERE/f'native_world_{seed}.npz')
            self.weights.append([(d[f'w{i}'],d[f'b{i}']) for i in range(3)])
        self.last=None
    def act(self,s,_):
        inc,log=self.base.act(s,None);u={a:v for a,v in s['allies'].items() if v['alive']};e=s['visible_enemies']
        state=frame(u,e);prev=self.last if self.last is not None else state;self.last=state
        alt=self.joint.act(s,None)[0] if self.joint else None
        if not u or not e or self.mode=='end' and len(u)>3:return inc,log
        if min(z['distance'] for a in u for z in s['relations'][a].values())>7.8:return inc,log
        candidates={tuple(inc)}
        if alt is not None:candidates.add(tuple(alt))
        if self.mode!='group':
            for a,v in u.items():
                i=index(a);rr=s['relations'][a];options=[1,*(6+index(k) for k,r in rr.items() if r['smac_attack_available'])]
                if self.mode not in ('target',):options+=list(map(int,s['movement_candidates'][a]))
                if self.mode=='hybrid':options=[inc[i],alt[i],1]+[j for j in options if j>=6]
                for j in options:
                    row=inc.copy();row[i]=j;candidates.add(tuple(row))
        original=tuple(inc);candidates=[original]+sorted(candidates-{original})
        if len(candidates)<=1:return inc,log
        b=len(candidates);actions=np.asarray(candidates)
        x=encode(np.broadcast_to(state,(b,10,6)),np.broadcast_to(prev,(b,10,6)),actions)
        vals=[];side=np.array([-1]*5+[1]*5,dtype='float32')
        changed=(actions!=actions[0]).sum(axis=1)
        for weights in self.weights:
            z=x
            for i,(w,bias) in enumerate(weights):
                z=z@w+bias
                if i<2:z=np.maximum(z,0)
            h1=np.minimum(np.clip(z[:,:,0],0,3)*24,state[:,3])
            h3=np.minimum(np.clip(z[:,:,1],0,3)*24,state[:,3])
            hits=(1/(1+np.exp(-np.clip(z[:,:,2],-12,12))))[:,:5]
            weighted=(.42*h1+.58*h3)*(1+.5*(state[:,0]==2)+.32/(.2+state[:,3]/25))*state[:,5]
            value=np.sum(weighted*side,axis=1)+np.sum(hits*state[:5,5]*np.where(state[:5,0]==2,2.3,.8),axis=1)
            vals.append(value-value[0])
        diffs=np.stack(vals);utility=.7*np.min(diffs,axis=0)+.3*np.mean(diffs,axis=0)-.55*changed
        best=int(np.argmax(utility));threshold=2.0 if self.mode=='group' else 3.5
        if utility[best]<threshold:best=0
        return list(candidates[best]),dict(base=inc,gain=float(np.round(utility[best],3)),changes=int(changed[best]))
