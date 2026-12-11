from study import *
if __name__=='__main__':
 s,*vals=sys.argv[1:];run([(s,a,int(i)) for i in vals for a in ('one_release','omit_release')],3)
