from study import *
if __name__=='__main__':
 jobs=[(s,a,i) for s,i in [('arch_D',29),('arch_V',16),('arch_X',13),('arch_D',21),('learn',6)] for a in ('protected_quorum','duo_primary','graduate','bounded_team')]
 run(jobs,4)
