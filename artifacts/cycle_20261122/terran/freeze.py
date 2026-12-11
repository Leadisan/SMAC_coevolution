"""Timestamp-independent content freeze for a candidate/paired control before model confirmation."""
from run import HERE,sha,arm_lock
import sys,json,datetime
def freeze(prefix,arm,note):
    arm_lock(arm);path=HERE/(prefix+'_freeze.json');assert not path.exists()
    record=dict(prefix=prefix,arm=arm,reason=note,when=datetime.datetime.now(datetime.timezone.utc).isoformat(),candidate_lock=sha(HERE/'locks'/f'{arm}.json'),incumbent_lock=sha(HERE/'locks/champ.json'),manifests={prefix+str(i):sha(HERE/'panels'/f'{prefix}{i}.json') for i in range(1,4)})
    assert all(not list((HERE/'games'/(prefix+str(i))/arm).glob('*/result.json')) for i in range(1,4))
    path.write_text(json.dumps(record,indent=2))
if __name__=='__main__':freeze(*sys.argv[1:])
