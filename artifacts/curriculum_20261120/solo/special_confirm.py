"""Evaluate both specialist arms wherever their shared public guard first becomes eligible."""
import os
import sys
from concurrent.futures import ProcessPoolExecutor
import glm_duel
from contact_v2 import ContactV2
from run_solo import HERE,ROOT,read,write,job

if __name__=='__main__':
    stage=sys.argv[1];n={'confirm2':96,'target2':64}[stage]
    freeze=read(HERE/'special_frozen.json')
    if not freeze['chosen']:raise RuntimeError('no specialty selected')
    idx=[]
    for i in range(n):
        base=read(HERE/f'games/{stage}/{i:03}/baseline/result.json')
        if any(w['obs'] and w['obs']['pair']=='74-73' for w in base['windows']):idx.append(i)
    write(HERE/f'{stage}_special_opportunities.json',dict(eligible=idx,n=n,selection='all baseline trajectories reaching the public Stalker versus one visible Zealot guard; modes share identity until that guard. Omitted scenes cannot change for either specialty-only arm.'))
    glm_duel.GlmDuel=ContactV2
    os.environ.update(SC2PATH=str(ROOT/'StarCraftII'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',
                      MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    jobs=[(stage,i,arm) for i in idx for arm in (freeze['chosen'],'shoot')]
    with ProcessPoolExecutor(max_workers=5) as ex:list(ex.map(job,jobs))
    print(stage,'eligible',len(idx),idx,flush=True)
