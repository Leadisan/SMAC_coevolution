import os
import sys
import glm_duel
from run_solo import ROOT,HERE,batch,read,sha
from contact_v2 import ContactV2

if __name__=='__main__':
    stage,arms,n,workers=sys.argv[1:]
    assert stage in ('extra','confirm2','target2')
    p=read(HERE/'revision_protocol.json')
    if stage in ('confirm2','target2'):
        m='fresh2.json' if stage=='confirm2' else 'target2.json'
        key='fresh2_sha' if stage=='confirm2' else 'targeted_sha'
        assert sha(HERE/m)==p[key]
    os.environ.update(SC2PATH=str(ROOT/'StarCraftII'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',
                      MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    glm_duel.GlmDuel=ContactV2
    batch(stage,arms,n,workers)
