"""Supplementary 300-opening Zerg factorial. Read old arms in place and run only the two missing arms."""
import sys
sys.dont_write_bytecode=True
from run_dual import HERE,native,sha,group,ProcessPoolExecutor
from datetime import datetime
from concurrent.futures import as_completed
def lock():
    freeze=native.read(HERE/'freeze.json')
    for path,expected in freeze['hashes'].items():
        assert sha(HERE/path)==expected,path
    integrity=native.read(HERE/'integrity.json')['splits']['confirmation']
    assert sha(HERE/'confirmation_rows.json')==integrity['rows_sha256']
    assert sha(HERE/'audit_confirmation.json')==integrity['audit_sha256']
    gate=HERE/'attribution_protocol.json'
    contract=dict(reason='Post-primary component attribution; source and threshold locks predate all 300 outcomes. Only the two missing arms are run, no training or change to either component.',seeds=[283100000,283101000,283102000],per=100,primary=['forecast','refined_both'],additional=['refined','guardtree'],intervention='Compare same seed and initial state under frozen 2x2, including whole-game pairing and first actual order divergence. Pooling and per-block contrasts; interaction B minus S minus T plus control.',freeze_sha256=sha(HERE/'freeze.json'),opening_manifest=sha(HERE/'confirmation.json'),primary_rows=integrity['rows_sha256'])
    if gate.exists():
        old=native.read(gate);old.pop('time');assert old==contract
    else:
        assert not any((HERE/'games/confirmation'/a).exists() for a in contract['additional'])
        native.put(gate,dict(time=datetime.now().astimezone().isoformat(),**contract))
    return contract
def run():
    cfg=lock()
    jobs=[('confirmation',arm,i) for i in range(300) for arm in cfg['additional'] if not (native.gpath('confirmation',arm,i)/'result.json').exists()]
    chunks=[jobs[i:i+12] for i in range(0,len(jobs),12)]
    with ProcessPoolExecutor(7) as pool:
        total=0
        for future in as_completed([pool.submit(group,chunk) for chunk in chunks]):
            total+=future.result(); print('new native games',total,'/',len(jobs),flush=True)
if __name__=='__main__':run()
