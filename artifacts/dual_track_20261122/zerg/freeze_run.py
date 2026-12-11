"""Create a one-time pre-test lock including the established forecast runtime and both candidate arms."""
import sys
sys.dont_write_bytecode=True
from run_dual import HERE,PREVIOUS,LEGACY,ROOT,native,sha
from pathlib import Path
import datetime,os
if __name__=='__main__':
    assert not (HERE/'freeze.json').exists()
    assert not list((HERE/'games/test').glob('*/*/result.json'))
    assert not list((HERE/'games/confirmation').glob('*/*/result.json'))
    endpoints=native.read(HERE/'audit_develop.json')
    assert all(endpoints[a]['total']['games']==24 for a in ('forecast','new','tree','both','refined','guardtree','refined_both'))
    release=dict(arms=['forecast','refined','guardtree','refined_both'],base='forecast',new='refined',tree='guardtree',both='refined_both')
    native.put(HERE/'release.json',release)
    old=native.read(LEGACY/'freeze_R2.json')['sha256']
    files=[HERE/p for p in ['run_dual.py','confirm_native.py','dual_policy.py','value_features.py','fit.py','fit_guard.py','tree.json','guard_tree.json','release.json','develop.json','test.json','confirmation.json','audit_dual.py']]
    for k,h in old.items():
        p=LEGACY/k
        assert sha(p)==h
        files.append(p)
    files.extend([LEGACY/'run.py',LEGACY/'policy.py',PREVIOUS/'cycle_policy.py',PREVIOUS/'macros.py'])
    native.put(HERE/'freeze.json',dict(time=datetime.datetime.now().astimezone().isoformat(),arms=release['arms'],confirm_arms=['forecast','refined_both'],training='Fresh-seeded full native continuations on prior training + 24 local development pairs; complete 24-opening factorial to be followed by 3 x 100 new opening pairs without adaptation.',decision='Existing forecast retained; no promotion on 24 alone. Baseline v combined locked before accessing any evaluation. Test selection never used for formal.',hashes={str(os.path.relpath(f,HERE)):sha(f) for f in files}))
