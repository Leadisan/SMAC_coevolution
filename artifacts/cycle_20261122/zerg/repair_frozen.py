"""Old cached workers are allowed to finish, then retry only missing formal games."""
from cycle import *
from formal_priority import work
if __name__=='__main__':
 count=7;slots=[1,3,5,7,9,11,13]
 with ProcessPoolExecutor(count) as pool:
    for k in range(500):
        if len(list((HOME/'games/confirm/formal_r1').glob('*/result.json')))==300:break
        list(pool.map(work,[(k,j,'confirm','formal_r1') for j in slots]))
