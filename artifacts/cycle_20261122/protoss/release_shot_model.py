"""Train three independent bootstrap rules only after every native action alternative is written."""
from study import *
from shot_mode import MODES
import subprocess
def ready():
 for s,n in [('arch_D',40),('arch_V',40),('learn',48)]:
    es=native.read(native.manifest(s))['episodes'][:n]
    for i,e in enumerate(es,1):
        if 'stalker' not in e['episode_config']['team_gen']['ally_team']:continue
        if any(not (native.home(s,a,i)/'completion.json').exists() for a in MODES[1:]):return False
 return True
if __name__=='__main__':
 while not ready():time.sleep(20)
 subprocess.run([sys.executable,str(HERE/'fit_shot.py')],check=True)
 register('learned_shot',HERE/'learned_shot.py',(HERE/'shot_mode.py',HERE/'shot_models.json'),parents=('pair_release','protected_shot','rare_retap'))
 register('adaptive_learned',HERE/'adaptive_team.py',(HERE/'teamwork.py',),parents=('ready_relay','learned_shot'))
 out=native.read(HERE/'shot_models.json');nas=sum(v['heldout']['net'] for v in out['folds'].values())
 if out['training']['net']>0 and nas>=0:
    run([('check','learned_shot',i) for i in range(1,65)],4)
 else:print('Withhold new deployment: change in leave-one-panel-out native wins',nas)
