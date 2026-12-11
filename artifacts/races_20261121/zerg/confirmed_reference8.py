"""Run the accepted R2 model on every same R4 opening using eight newly available native slots."""
import json,fcntl,time,hashlib
from concurrent.futures import ProcessPoolExecutor
from run import run,HERE
from audit import measure
def item(i):
    if (HERE/'games/testD/forecast'/f'{i:03d}'/'result.json').exists():return
    while True:
        for j in range(27,35):
            with (HERE/'slots'/str(j)).open('a') as slot:
                try:fcntl.flock(slot,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:continue
                return run(('testD','forecast',i))
        time.sleep(.25)
if __name__=='__main__':
    freeze=json.loads((HERE/'freeze_R4_R2_reference.json').read_text())
    assert all(hashlib.sha256((HERE/k).read_bytes()).hexdigest()==v for k,v in freeze['sha256'].items())
    with ProcessPoolExecutor(8) as ex:list(ex.map(item,range(300)))
    for k in ('split_new','crossplan_wing'):
        while len(list((HERE/'games/testD'/k).glob('*/result.json')))!=300:time.sleep(3)
        measure('testD','forecast',k)
    measure('testD','forecast','screen_snipe')
    pvals=sorted((json.loads((HERE/f'audit_testD_{a}_vs_forecast.json').read_text())['strata']['all']['p_two_sided'],a) for a in ('split_new','crossplan_wing'))
    prev=0.;out={}
    for i,(pv,a) in enumerate(pvals):prev=max(prev,min(1,(len(pvals)-i)*pv));out[a]=prev
    (HERE/'testD_R2_reference_Holm.json').write_text(json.dumps(out,indent=2));print('R2 reference complete',out,flush=True)
