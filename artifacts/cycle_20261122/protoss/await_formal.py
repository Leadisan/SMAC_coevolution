"""Release all native outcomes atomically only after every scheduled pair is complete."""
from formal import *
if __name__=='__main__':
 ss=sys.argv[1].split(',')
 while True:
    if all((HERE/f'freeze_{s}.json').exists() for s in ss):
        arms={s:native.read(HERE/f'freeze_{s}.json')['arm'] for s in ss}
        if all((native.home(s,a,i)/'completion.json').exists() for s in ss for i in range(1,101) for a in (BASE,arms[s])):break
    time.sleep(10)
 release(ss)
