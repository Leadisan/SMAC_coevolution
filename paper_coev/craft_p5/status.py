from choices import *
import collections,datetime
print(datetime.datetime.now().isoformat(timespec='seconds'))
def count(path):return dict(sorted(collections.Counter(p.stem if p.stem!='accepted'else p.parent.name for p in W.glob(path)).items()))
print('calls',count('25*/calls/*/accepted.json'))
print('train',count('25*/*.json'),len(list(W.glob('units/*/*.json'))))
print('held',dict(collections.Counter(p.parent.name for p in W.glob('held/*/*/index.json'))))
for p in (W/'logs').glob('*.log'):
    lines=p.read_text().splitlines()
    if any('Traceback' in k or 'retry' in k for k in lines):print(p.stem,lines[-3:])
for k in DIAG+['stats','ppo','open','full','late','matched','cross']:
    for r in ([1]if k in DIAG else [1,2,3]):
        if key(k,r)!=k+str(r):continue
        v=[load(p)['dev']['wins']for p in W.glob(f'25*/{k}{r}.json')]
        if len(v)==32:print(k+str(r),round(sum(v)/len(v)/B*100,2),end=' ')
print()
