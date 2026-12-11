"""Freeze a composed arm along with every team policy module it imports."""
import sys
from native import HERE, ROOT, STUDY, arm_path, frozen, read, write
arm,filename,variant,*dependencies=sys.argv[1:]
source=STUDY/filename
files={**read(arm_path('incumbent'))['sources'],**frozen(HERE/'team_match.py')}
for p in (source,*(STUDY/name for name in dependencies)):
    files.update(frozen(p))
write(arm_path(arm),dict(module=str(source.relative_to(ROOT)),variant=variant,sources=files))
