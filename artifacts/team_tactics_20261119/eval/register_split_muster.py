"""Pin the sole follow-up combination and its component closures."""
from native import HERE,ROOT,STUDY,arm_path,frozen,read,verify,write

arm='split_muster'
parts=['kite','muster_contact']
files={**frozen(STUDY/'split_muster.py'),**frozen(HERE/'team_match.py')}
for name in parts:
    pkg=read(arm_path(name))
    verify(pkg['sources'])
    files.update(pkg['sources'])
    files.update(frozen(arm_path(name)))
for dep in ('policy.py','rotation.py','staged.py'):
    files.update(frozen(STUDY/dep))
write(arm_path(arm),dict(module=str((STUDY/'split_muster.py').relative_to(ROOT)),variant=arm,sources=files,components=parts))
