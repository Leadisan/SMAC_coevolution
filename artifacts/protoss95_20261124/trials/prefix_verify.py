from decision import HERE,read
from prefix_fit import FULL
from learn import location,episode,frames
def main():
    cases=[]
    for s in ('train1','train2','train3'):
        for i in range(1,5):
            p=location(s,'prefix_600',i);o=episode(p);t=frames(p);same=[]
            for a in FULL:
                other=location(s,a,i);q=frames(other)
                if len(q)!=len(t):continue
                if all(all(f[k]==g[k] for k in ('step','allies','visible_enemies','before','masks','actions')) for f,g in zip(q,t)):
                    assert o['outcome']==episode(other)['outcome'] and o['initial_state_sha256']==episode(other)['initial_state_sha256']
                    same.append(a)
            assert same,(s,i)
            cases.append(dict(panel=s,i=i,matches=same,outcome=o['outcome']))
    path=HERE/'reports/prefix600_native_parity.json';import json;path.write_text(json.dumps(cases,indent=2));print(cases)
if __name__=='__main__':main()
