from programs import *
def schedule(s):
    out={}
    def add(name,k,off=(),older=None):
        out[name]={'model':k,'disabled':sorted(off),'older_gates':older}
    add('base','base')
    for arm in ARMS:
        for t in range(1,5):
            add(arm+str(t),key(arm,t))
    n=lambda k:len(load(root(s)/(k+'.json'))['bank'])
    add('new_off','full4',range(n('full3'),n('full4')))
    add('previous_gate','full4',older='full3')
    add('all_off','full4',range(n('full4')))
    ood={arm+'4':out[arm+'4'] for arm in ARMS}
    return dict(id=out,ood=ood)
