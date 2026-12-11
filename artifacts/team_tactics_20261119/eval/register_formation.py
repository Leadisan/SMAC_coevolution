"""Register one composed policy, pinning both source policies and their dependencies."""
from pathlib import Path
import sys
from native import HERE,ROOT,STUDY,arm_path,frozen,read,verify,write
sys.path.insert(0,str(STUDY))
from formation import REGISTRY


def register(variant):
    compact,spread=REGISTRY[variant]
    files={**frozen(STUDY/'formation.py'),**frozen(HERE/'team_match.py')}
    components={}
    for name in (compact,spread):
        package=read(arm_path(name))
        verify(package['sources'])
        files.update(package['sources'])
        files.update(frozen(arm_path(name)))
        components[name]=package['variant']
    arm='opening_'+variant
    write(arm_path(arm),dict(module=str((STUDY/'formation.py').relative_to(ROOT)),variant=variant,sources=files,components=components))
    print(arm)

if __name__=='__main__':register(sys.argv[1])
