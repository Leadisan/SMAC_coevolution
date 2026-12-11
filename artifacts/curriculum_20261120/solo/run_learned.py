"""Native evaluation of the immutable fitted contact selector."""
import os
import sys
import glm_duel
from learned_contact import LearnedContact
from run_solo import ROOT,HERE,batch,read,sha

if __name__=='__main__':
    model=read(HERE/'learned_model.json')
    assert sha(HERE/'learned_contact.py')==model['inputs_sha']['executor']
    os.environ.update(SC2PATH=str(ROOT/'StarCraftII'),OPENBLAS_NUM_THREADS='1',
                      OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    glm_duel.GlmDuel=LearnedContact
    batch('fresh','learned',*sys.argv[1:])
