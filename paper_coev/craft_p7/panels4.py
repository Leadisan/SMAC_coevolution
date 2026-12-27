from choices import *
def schedule(s):
    configs={}
    def add(name,k,t=None,off=(),drop=''):
        configs[name]=dict(model=k,tactics=t or k,disabled=list(off),drop=drop)
    for a in ARMS:
        for r in range(1,4):add(a+str(r),key(a,r))
    add('base','base')
    n=lambda k:len(load(root(s)/(k+'.json'))['bank'])
    # Inference only comparisons. No parameter transfer.
    off=range(n('init1'),n('f113'))
    add('withoutT','f113',drop='all')
    add('withoutD','f113',off=off)
    add('withoutBoth','f113',off=off,drop='all')
    add('withoutAll','f113',off=range(n('f113')),drop='all')
    add('withoutPriority','f113',drop='priority')
    add('withoutRoute','f113',drop='route')
    add('withoutLast','f113',off=range(n('f112'),n('f113')))
    add('keepPreviousT','f113','f112')
    add('preT2','init1','f112')
    add('preT3','f112','f113')
    return dict(id=configs,ood={a+'3':configs[a+'3']for a in ARMS})
