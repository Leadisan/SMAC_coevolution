from study import *
if __name__=='__main__':
 s,arms,start,end,workers=sys.argv[1:];run([(s,a,i) for i in range(int(start),int(end)+1) for a in arms.split(',')],int(workers))
