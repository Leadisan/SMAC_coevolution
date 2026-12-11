"""Filter publicly inferred assignments across successive observations."""
from track_features import PublicTracker
import math
class Filter(PublicTracker):
    def __init__(self,weights,params):
        super().__init__();self.w=weights;self.params=params;self.previous={}
    def observe(self,allies,enemies):
        obs=super().observe(allies,enemies);out={}
        for e,fs in obs.items():
            i=len(self.past)-1;moving=i>0 and e in self.past[i-1][1] and math.dist(enemies[e][1],self.past[i-1][1][e][1])>.2
            alpha=self.params[0] if moving else self.params[1]
            scores={a:sum(v*w for v,w in zip(x,self.w)) for a,x in fs.items()}
            mi=max(scores.values()); probs={a:math.exp(b-mi) for a,b in scores.items()};z=sum(probs.values());pold=self.previous.get(e,{})
            if pold and max(pold,key=pold.get) in allies:
                mixed={a:(probs[a]/z)**(.60 if moving else .40)*max(.018,pold.get(a,0))**alpha for a in probs}
            else:mixed=probs
            q=sum(mixed.values());self.previous[e]={a:v/q for a,v in mixed.items()}
            out[e]={a:[*x,math.log(max(1e-12,mixed[a]/q))-scores[a]] for a,x in fs.items()}
        return out
