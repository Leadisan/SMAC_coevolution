from choices import *
def schedule(s):
    out={}
    def add(name,k,off=(),older=None):
        out[name]={'model':k,'disabled':sorted(off),'older_gates':older}
    add('base','base')
    for arm in ARMS:
        for t in range(1,4):add(arm+str(t),key(arm,t))
    n=lambda k:len(load(root(s)/(k+'.json'))['bank'])
    add('new_off','f113',range(n('f12'),n('f113')))
    add('previous_gate','f113',older='f12')
    add('all_off','f113',range(n('f113')))
    add('m_all_off','m113',range(n('m113')))
    add('old_off','f113',range(n('f12')))
    return dict(id=out,ood={a+'3':out[a+'3'] for a in ARMS})
