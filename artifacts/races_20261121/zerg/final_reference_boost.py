"""After all R4 comparisons finish, recycle fifteen free slots for the same accepted reference only."""
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from last_eight import job
from boost_confirm import work
from run import HERE
if __name__=='__main__':
    assert all(len(list((HERE/'games/testD'/a).glob('*/result.json')))==300 for a in ('screen_snipe','split_new','crossplan_wing'))
    with ProcessPoolExecutor(8) as p8,ProcessPoolExecutor(7) as p7:
        evens=p8.map(job,[('testD','forecast',i) for i in reversed(range(0,300,2))])
        odds=p7.map(work,[('testD','forecast',i) for i in reversed(range(1,300,2))])
        print(dict(Counter(evens)),dict(Counter(odds)),flush=True)
