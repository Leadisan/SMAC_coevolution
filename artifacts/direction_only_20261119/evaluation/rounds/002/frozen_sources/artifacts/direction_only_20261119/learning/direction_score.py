"""Portable inference for the counterfactual direction-outcome model."""
import numpy as np

OUTCOMES=('joint','safe_joint','actual','loss','death','known')


def predict(params, matrix):
    mean=np.asarray(params['mean'])
    scale=np.asarray(params['scale'])
    h=np.clip((np.asarray(matrix)-mean)/scale,-5,5)
    for layer in params['layers'][:-1]:
        h=np.tanh(h@np.asarray(layer['weight']).T+np.asarray(layer['bias']))
    out=params['layers'][-1]
    logits = h @ np.asarray(out['weight']).T + np.asarray(out['bias'])
    return 1/(1+np.exp(-np.clip(logits,-40,40)))


def pair_features(matrix, anchor, transform):
    use=np.asarray(transform['indices'],int)
    base=matrix[:,use]
    if 'contact' in transform:
        c=transform['contact']
        z=matrix[:,c['indices']] @ np.asarray(c['v']) + c['bias']
        fraction=1./(1.+np.exp(-np.clip(z,-30,30)))
        cur,static,dynamic,standing,projected=c['geometry_indices']
        realized_margin=matrix[:,cur]+fraction*(matrix[:,static]-matrix[:,cur])+(matrix[:,dynamic]-matrix[:,static])
        realized_coverage=matrix[:,standing]+fraction*(matrix[:,projected]-matrix[:,standing])
        base=np.column_stack((base,fraction,realized_margin,realized_coverage))
    delta=base-base[anchor]
    context=matrix[anchor,np.asarray(transform['context'],int)]
    # Direction relative to the common reference at that exact decision, including
    # signed and asymmetric large changes plus interaction with opening health and cooldown.
    return np.column_stack((delta, np.maximum(0.,delta), np.minimum(0.,delta),
                            (delta[:,:,None]*context[None,None,:]).reshape(len(matrix),-1)))


def relative_choose(params, features, strong):
    allowed=sorted(features)
    ref=allowed.index(strong)
    matrix=np.asarray([features[a] for a in allowed])
    transform=params['pair_model']
    x=pair_features(matrix,ref,transform)
    # No free intercept: the reference option always has exactly zero advantage.
    estimates=(x/np.asarray(transform['scale']))@np.asarray(transform['weight']).T
    fix,reg,coverage,loss,death=estimates.T
    d=params['decision']
    score=fix-d['regression_cost']*reg-d['safety_cost']*(loss+death)+d['cover_weight']*coverage
    safe=(coverage >= -d['coverage_tolerance']) & (loss <= d['loss_tolerance']) & (death <= d['death_tolerance'])
    safe[ref]=True
    best=int(np.argmax(np.where(safe,score,-np.inf)))
    action=allowed[best] if score[best]>d['switch_margin'] else strong
    audit={str(a):dict(fix_gain=float(fix[i]),regression=float(reg[i]),actual_diff=float(coverage[i]),
                      loss_diff=float(loss[i]),death_diff=float(death[i]),score=float(score[i]),eligible=bool(safe[i]))
           for i,a in enumerate(allowed)}
    return action,audit


def choose(params, features, strong):
    if 'pair_model' in params:
        return relative_choose(params,features,strong)
    allowed=sorted(features)
    assert len(allowed)>=2 and strong in allowed
    pred=predict(params,[features[a] for a in allowed])
    assert np.isfinite(pred).all()
    d=params['decision']
    s=allowed.index(strong)
    if d['arm']=='control':
        score=pred[:,0]
        safe=np.ones(len(allowed),bool)
    else:
        j=0 if d['label_mode']=='joint_only' else 1
        score=pred[:,j]+.35*pred[:,2]-d['loss_weight']*(pred[:,3]+pred[:,4])
        safe=(pred[:,2]>=pred[s,2]-.10)&(pred[:,4]<=pred[s,4]+.03)
    safe[s]=True
    best=int(np.argmax(np.where(safe,score,-np.inf)))
    move=allowed[best] if score[best]-score[s]>d['switch_margin'] else strong
    audit={str(a):dict(zip(OUTCOMES,map(float,pred[i])),score=float(score[i]),eligible=bool(safe[i])) for i,a in enumerate(allowed)}
    return move,audit
