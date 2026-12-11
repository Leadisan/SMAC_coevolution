"""Joint native queue of an incumbent and a prospectively frozen new policy."""
from concurrent.futures import ProcessPoolExecutor
import sys
from formal import native,HERE,process,freeze
if __name__=='__main__':
    s,a=sys.argv[1:3]
    freeze(s,a)
    cfg=native.read(HERE/f'primary_{s}.json')
    assert cfg['arm_sha']==native.sha(native.arm_path(a))
    native.verify(native.read(native.arm_path(a))['sources'])
    jobs=[(s,k,i) for i in range(1,cfg['n']+1) for k in ('four_unit',a)]
    with ProcessPoolExecutor(8) as pool:list(pool.map(process,jobs))
