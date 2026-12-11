from budgeted import guarded,ProcessPoolExecutor
if __name__=='__main__':
    scenes=[('dev',6),('refine',25),('refine',27),('refine',30),('devB',13),('devB',15),('refine',24),('refine',26),('devB',16),('devB',18)]
    jobs=[(s,a,i) for s,i in scenes for a in ('screen_snipe','rescue_push','rescue_meet','rescue_early')]
    with ProcessPoolExecutor(12) as p:list(p.map(guarded,jobs))
