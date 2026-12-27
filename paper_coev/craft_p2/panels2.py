"""Predeclared paired evaluation and within-library interventions. No holdout decisions."""
from controls import *
ARMS=['open','ppo','router','stats','full','late','route','need']
def schedule(s):
    def get(key):return load(root(s)/(key+'.json'))
    out={}
    def add(name,key,routes=None,local=None):
        out[name]=dict(weights=key,local=local or key,routes=routes or get(key)['best'])
    add('base','base')
    for a in ARMS:
        for i in (range(1,5) if a not in ('need','route','late') else [4]):
            add(a+str(i),compose(s,a,i))
    for i in range(2,5):
        key=compose(s,'full',i-1)
        for arm in ['full','open']:
            add('proposal_'+arm+str(i),key,get(arm+str(i))['spec']['routes'])
    for k in ['full4','open4','ppo4','stats4','router4']:
        card=get(k)['card']
        cnt=np.array(card['cell_n_then_wins'])[:,1:]
        add(k+'_remote',k,[BASE[i] for i in cnt[:,:4].argmax(1)])
        add(k+'_global',k,[BASE[cnt.sum(0).argmax()]]*8)
        if k in ['full4','open4']:
            add(k+'_own',k,get(k)['spec']['routes'])
    add('full4_openplan','full4',get('open4')['spec']['routes'])
    add('full4_baseplan','full4',get('base')['best'])
    add('full4_previous','full4',get('full3')['best'])
    add('base_newplan','base',get('full4')['best'])
    # Factorial swap: only warrior local policy vs complementary roles, R1/R4, same route.
    for k in ['open1','full4']:
        for donor in ['open1','full4']:
            add(k+'_with_'+donor,k,get('full4')['best'],donor)
        for mode in ['s10','l10']:
            add(k+'_'+mode,k,[mode]*8)
    # Development-only observation led to crossing curves as a secondary diagnostic.
    for k in ['full2','full3']:
        for mode in ['s10','l10']:add(k+'_'+mode,k,[mode]*8)
    # Oracle envelope for diagnosis only. Never deploy outcomes chosen on the test set.
    for k in ['base','full4','ppo4']:
        for mode in BASE:add(k+'_'+mode,k,[mode]*8)
    return out
