from summary import *
from queue_games import add
if __name__=='__main__':
    stage,arm,predicate,num,priority=sys.argv[1:]
    for i in range(1,int(num)+1):
        trace=gettrace(stage,'protect',i)
        if (predicate=='compact')==(not features(trace[0])['spread']):
            add(stage,arm,i,i,int(priority))
