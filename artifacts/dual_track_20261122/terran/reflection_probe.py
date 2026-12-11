from concurrent.futures import ProcessPoolExecutor
from experiment import HERE,ROOT,native,digest,write,run_job
name='implicit_support'
lock=dict(native.read(HERE/'locks/join_line.json'))
for f in [HERE/(name+'.py'),HERE/'reflection_probe.py']:
    lock[str(f.relative_to(ROOT))]=digest(f)
path=HERE/'locks'/(name+'.json')
if path.exists():
    assert lock==native.read(path)
else:
    write(path,lock)
if __name__=='__main__':
    with ProcessPoolExecutor(1) as ex:
        for r in ex.map(run_job,[('Dev',name,i) for i in range(1,25)]):print(*r,flush=True)
