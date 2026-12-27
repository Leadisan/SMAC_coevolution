"""Independent standard-library tally from terminal JSON, including suffix splits and budget."""
from pathlib import Path
import json,csv,hashlib,collections
root=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
res=read(root/'results.json')
seal=read(root/'sealed.json')
assert sha(root/'sealed.json')==res['seal']
arms='F S T D C noI noD neither'.split()
data=[];fixtures={};dev={};q=0;b=0;d=0;n=0
for s in range(31101,31119):
    p=root/str(s)
    for k in 'IFS':
        f=p/(k+'.plan.json')
        assert sha(f)==seal['plans'][f'{s}/{k}']
        m=p/'calls'/k/str(read(f)['attempt'])/'result.json'
        assert sha(m)==read(f)['receipt'] and read(m)['status']=='complete'
        n+=1
    for k in 'ISFTDC':
        x=read(p/(k+'.json'))
        assert sha(p/(k+'.json'))==seal['stages'][f'{s}/{k}'] and x['ck']==sha(p/(k+'.pt'))
        spent=sum(h['steps']for h in x['ledger'])
        assert spent==6144
        b+=spent
    for label in ['Bfull','Boff','Ifull','Ioff']:
        x=read(p/(label+'.dev.json'))
        for e in x['episodes']:
            d+=len(e['trace'])
            assert e['initial_state_hash']==dev.setdefault(e['seed'],e['initial_state_hash'])
    ts=[]
    for k in arms:
        h=root/'held'/str(s)
        x=read(h/(k+'.json'))
        assert x['stamp']==res['seal'] and sha(h/(k+'.npz'))==x['state']
        assert len(x['episodes'])==80
        for j,e in enumerate(x['episodes']):
            assert e['seed']==22200000+j
            assert e['initial_state_hash']==fixtures.setdefault(j,e['initial_state_hash'])
            assert e['win'] in [0,1] and (not e['win'] or e['trace'][-1][19]==5)
            q+=len(e['trace'])
        ts.append([e['win']for e in x['episodes']])
    for j,t in enumerate(zip(*ts)):data.append(dict(seed=s,layout=22200000+j,**dict(zip(arms,t))))
assert len(set(fixtures.values()))==80 and not set(fixtures.values()).intersection(dev.values())
assert n==54 and b+d+q==res['costs']['total_joint_steps'] and b==663552
for k in arms:
    assert sum(e[k] for e in data)==res['wins'][k]
assert len(data)==1440
for h in res['contrasts'][:4]:
    u,v=h['name'].split('-')
    delta=[e[u]-e[v] for e in data]
    assert delta.count(1)==h['up'] and delta.count(-1)==h['down']
    assert abs(h['diff']-100*sum(delta)/1440)<1e-8
print('Verified',n,'calls,',b,d,q,'steps,',len(data),'pairs',res['wins'])
for g in range(8):
    r=[v for v in data if v['layout']%8==g]
    print(g,[sum(v[k]for v in r) for k in arms])
