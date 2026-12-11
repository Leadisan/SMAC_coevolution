"""Evaluate static enemy weapon circles at a learned, collision-adjusted travel distance."""
import math
import numpy as np
from contact_features import NAMES as CONTACT_NAMES, extract as contact_extract
from features import predicted_move

NAMES=CONTACT_NAMES+tuple(f'circle_{i}_{k}' for i in range(5) for k in ('start','end'))


def extract(payload, owner, target, lower, inputs, previous=None):
    x=contact_extract(payload,owner,target,lower,inputs,previous)
    state=payload['state']; aid=f'u{owner}';actor=state['allies'][aid]
    origin=actor['position'];allowed={'any','air' if actor['is_flying'] else 'ground'}
    for a in lower:
        endpoint=predicted_move(state,aid,a)['destination']; vec=[b-o for b,o in zip(endpoint,origin)]
        length=math.hypot(*vec);direction=[v/length for v in vec]
        intervals=[]
        for key,u in state['visible_enemies'].items():
            rel=state['relations'][aid].get(key,{})
            if rel.get('enemy_weapon_range_status') not in ('in_range','out_of_range'):continue
            weapons=state['unit_type_profiles'][str(u['unit_type_id'])].get('weapons',[])
            ranges=[w['range'] for w in weapons if w['target_type'] in allowed and w.get('range') is not None]
            if not ranges:continue
            radius=max(ranges)+actor['radius']+u['radius'];delta=[b-o for b,o in zip(u['position'],origin)]
            along=sum(x*y for x,y in zip(delta,direction))
            side2=max(0.,sum(v*v for v in delta)-along*along)
            if side2<=radius*radius:
                span=math.sqrt(max(0.,radius*radius-side2))
                t0=(along-span)/length;t1=(along+span)/length
                if t1>=0 and t0<=1:
                    intervals.append((max(-1.,t0),min(2.,t1)))
        intervals.sort()
        intervals.extend([(3.,-2.)]*(5-len(intervals)))
        raw=[c for pair in intervals for c in pair]
        x[a].extend(raw)
        checked=sum(lo-1e-7<=1<=hi+1e-7 for lo,hi in intervals)
        official=inputs['projected'].get(a,inputs['projected'].get(str(a)))
        assert int(official)==checked,(a,official,checked)
    return x


def design(matrix,ref,t):
    base=matrix[:,t['indices']]
    if 'contact' in t:
        c=t['contact'];z=matrix[:,c['indices']] @ np.asarray(c['v']) + c['bias']
        ratio=1/(1+np.exp(-np.clip(z,-30,30)))
        cur,static,dynamic,standing,projected=c['geometry_indices']
        margin=matrix[:,cur]+ratio*(matrix[:,static]-matrix[:,cur])+(matrix[:,dynamic]-matrix[:,static])
        circles=matrix[:,-10:].reshape(len(matrix),5,2)
        # A small symmetric grid around the conditional travel estimate expresses
        # collision-model error near a discrete range boundary.
        count=[]
        confirmed=[]
        for offset in (-.10,0.,.10):
            pos=np.clip(ratio+offset,0,1)[:,None]
            n=((circles[:,:,0]<=pos)&(pos<=circles[:,:,1])).sum(1)/5
            count.append(n);confirmed.append(n<matrix[:,standing]-.001)
        cov=np.mean(count,axis=0);drop=np.mean(confirmed,axis=0)
        base=np.column_stack((base,ratio,margin,cov,drop))
    delta=base-base[ref]
    context=matrix[ref,t['context']]
    return np.column_stack((delta,np.maximum(0.,delta),np.minimum(0.,delta),
                            (delta[:,:,None]*context[None,None,:]).reshape(len(matrix),-1)))


def choose(model,features,strong):
    actions=sorted(features); ref=actions.index(strong)
    m=np.asarray([features[a] for a in actions]);t=model['pair_model']
    pred=(design(m,ref,t)/np.asarray(t['scale']))@np.asarray(t['weight']).T
    fix,reg,cov,loss,dead=pred.T;d=model['decision']
    score=fix-d['regression_cost']*reg+d['cover_weight']*cov-d['safety_cost']*(loss+dead)
    ok=(cov>=-d['coverage_tolerance'])&(loss<=d['loss_tolerance'])&(dead<=d['death_tolerance'])
    ok[ref]=True;best=np.argmax(np.where(ok,score,-np.inf))
    chosen=actions[best] if score[best]>d['switch_margin'] else strong
    details={str(a):dict(fix_gain=float(fix[i]), regression=float(reg[i]),actual_diff=float(cov[i]),loss_diff=float(loss[i]),
                          death_diff=float(dead[i]),score=float(score[i]),eligible=bool(ok[i])) for i,a in enumerate(actions)}
    return chosen,details
