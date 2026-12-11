"""The secondary candidate must not consume native slots before both primary panels are complete."""
import json,hashlib,fcntl,time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from budgeted import HERE
from run import run
from audit import measure
from confirmed_report import main
from conditional_checks import check
def native_task(i):
   dest=HERE/'games/testD/crossplan_wing'/f'{i:03d}'
   if (dest/'result.json').exists():return
   while True:
      for n in range(19):
         with (HERE/'slots'/str(n)).open('a') as slot:
            try:fcntl.flock(slot,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:continue
            return run(('testD','crossplan_wing',i))
      time.sleep(.35)
def finish():
    measure('testD','screen_snipe','crossplan_wing');measure('testD','split_new','crossplan_wing')
    ps=[('primary',HERE/'audit_testD_split_new_vs_screen_snipe.json'),('secondary',HERE/'audit_testD_crossplan_wing_vs_screen_snipe.json')]
    values=sorted([(json.loads(p.read_text())['strata']['all']['p_two_sided'],k) for k,p in ps]);prev=0.;corr={}
    for j,(p,k) in enumerate(values):prev=max(prev,min(1,(len(values)-j)*p));corr[k]=prev
    (HERE/'testD_Holm.json').write_text(json.dumps(corr,indent=2));main()
if __name__=='__main__':
    primary=[('testC','forecast'),('testC','screen_snipe'),('testD','screen_snipe'),('testD','split_new')]
    while not all(len(list((HERE/'games'/s/a).glob('*/result.json')))==300 for s,a in primary):time.sleep(8)
    f=json.loads((HERE/'freeze_R4_secondary.json').read_text());assert all(hashlib.sha256((HERE/n).read_bytes()).hexdigest()==h for n,h in f['sha256'].items())
    print('Primaries complete; start the precommitted secondary native arm.',flush=True)
    with ProcessPoolExecutor(19) as ex:list(ex.map(native_task,range(300)))
    while not (HERE/'audit_testD_split_new_vs_screen_snipe.json').exists():time.sleep(5)
    finish()
