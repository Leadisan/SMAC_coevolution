"""Evaluate the other end of the same frozen, seed-complete formal list through the shared slot cap."""
from study import *
if __name__=='__main__':
 splits=sys.argv[1].split(',');arms={s:native.read(HERE/f'freeze_{s}.json')['arm'] for s in splits}
 jobs=[(s,arms[s],i) for i in range(100,0,-1) for s in splits]
 run(jobs,int(sys.argv[2]))
