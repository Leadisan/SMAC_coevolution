from run import native,ROOT,HERE
for arm in ('priority2','rotate2'):
    lock=native.read(native.arm_path('rotate'))
    code=HERE/'refined.py'
    native.write(native.arm_path(arm),dict(module=str(code.relative_to(ROOT)),variant=arm,sources={**lock['sources'],**native.frozen(code)}))
