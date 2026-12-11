from study import *
if __name__=='__main__':
 ids=list(map(int,sys.argv[1:]));run([('dev',a,i) for i in ids for a in ('solo_first_shot','skip_first_shot')],3)
