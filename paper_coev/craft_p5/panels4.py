from choices import *
def schedule(s):
    out={}
    def add(name,k,off=(),older=None):
        out[name]={'model':k,'disabled':sorted(off),'older_gates':older}
    add('base','base')
    for arm in ARMS:
        for t in range(1,4):add(arm+str(t),key(arm,t))
    for arm in DIAG:add(arm,arm+'1')
    n=lambda k:len(load(root(s)/(k+'.json'))['bank'])
    add('new_off','full3',range(n('full2'),n('full3')))
    add('previous_gate','full3',older='full2')
    add('all_off','full3',range(n('full3')))
    return dict(id=out,ood={a+'3':out[a+'3'] for a in ARMS},confirm={k:out[k]for k in DIAG})
