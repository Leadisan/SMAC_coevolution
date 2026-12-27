from common4 import *
import time
from collections import Counter
def summary():
    print(time.strftime('%H:%M:%S'))
    if (W/'failed').exists():print('FAILED')
    receipts=list(W.glob('24*/calls/*/try_*/result.json'))
    calls=list(W.glob('24*/calls/*/try_*/request.json'))
    counts=Counter(p.stem for p in W.glob('24*/plans/*.json'))
    waiting=[time.time()-load(p)['started_unix']for p in calls if not (p.parent/'result.json').exists()]
    print('accepted',sum(counts.values()),'of',len(calls),dict(counts),'live',len(waiting),'oldest',round(max(waiting or [0])))
    print('stage    teams/16   dev%       stage    teams/16   dev%')
    rows=[]
    for name in ['base']+[arm+str(i)for arm in ARMS for i in range(1,5) if arm+str(i)==key(arm,i)]:
        x=[load(root(s)/(name+'.json'))['dev']['wins'] for s in SEEDS if (root(s)/(name+'.json')).exists()]
        if x:rows.append(f'{name:10s} {len(x):2d}      {np.mean(x)/10.24:5.2f}')
    for i in range(0,len(rows),2):print('      '.join(rows[i:i+2]))
    print('sealed', (W/'sealed.json').is_file(),'panels',len(list(W.glob('held/*/*/index.json'))))
if __name__=='__main__':summary()
