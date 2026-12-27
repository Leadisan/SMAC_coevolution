from play import *
assert device.type=='cuda'
i=int(sys.argv[1])
s=SEEDS[i]
assert i<3
vec=StrictVec(N,base_seed=s*100)
try:base_run(vec,s)
finally:vec.close()
r=read(path(s)/'base.json')
for t in SEEDS[i+3::3]:
    assert ck(t)==ck(s)
    save(path(t)/'base.json',r)
print('complete',i,s,len(r['dev']),time.time(),flush=True)
