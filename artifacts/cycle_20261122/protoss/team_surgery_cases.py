from study import *
if __name__=='__main__':
 s=sys.argv[1];ids=[int(k) for k in sys.argv[2].split(',')]
 run([(s,a,i) for i in ids for a in ('wave_one_joint','wave_one_move','wave_one_fire','wave_omit_first','wave_shoot')],5)
