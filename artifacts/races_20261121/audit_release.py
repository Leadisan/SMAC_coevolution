"""Independent whole-game verifier across the SMACv2 race-specific native harnesses."""
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def verified(d):
    if (d/'completion.json').exists():
        rc=read(d/'completion.json');d=d/str(rc['attempt']);assert rc['sha']==sha(d/'result.json')
        r=read(d/'result.json');e=r['episode'];assert e['complete'] and e['balance_audit']['passed']
        assert r['trace_sha']==sha(d/'trace.jsonl.gz') and e['replay_sha256']==sha(d/'episode.SC2Replay')
        assert r['archive']['game_version'].startswith('4.10.0')
        return e['sc2_seed'],e['scenario_sha256'],e['initial_state_sha256'],e['outcome']
    r=read(d/'result.json')
    if 'errors' in r:
        assert r['replay_sha']==sha(d/'episode.SC2Replay') and r['trace_sha']==sha(d/'trace.json.gz')
    else:
        assert r['replay']==sha(d/'episode.SC2Replay') and r['trace']==sha(d/'trace.gz')
    return r['seed'],r['scenario'],r['initial'],r['outcome']
def wilson(w,n):
    p=w/n;z=1.95996398454;r=1+z*z/n
    c=(p+z*z/(2*n))/r;rad=z*math.sqrt((p*(1-p)+z*z/(4*n))/n)/r
    return [c-rad,c+rad]
def score(loc,baseline,challenger):
    paths=sorted(baseline.glob('[0-9]*'));others={p.name for p in challenger.glob('[0-9]*')}
    assert len(paths)==300 and {p.name for p in paths}==others,(loc,len(paths),len(others))
    a,b=Counter(),Counter();g=l=0;seeds=set();hashes=set()
    for x in paths:
        left=verified(x);right=verified(challenger/x.name)
        assert left[:3]==right[:3] and left[0] not in seeds and left[1] not in hashes
        seeds.add(left[0]);hashes.add(left[1]);a[left[3]]+=1;b[right[3]]+=1
        g+=left[3]!='win' and right[3]=='win';l+=left[3]=='win' and right[3]!='win'
    p=min(1.,2*sum(math.comb(g+l,k) for k in range(min(g,l)+1))/2**(g+l))
    return {'panel':loc,'n':len(paths),'base':dict(a),'candidate':dict(b),
            'candidate_rate':b['win']/300,'wilson95':wilson(b['win'],300),'gained':g,'lost':l,
            'paired_p_two_sided':p,'over85':b['win']>255,'low_seed':min(seeds),'high_seed':max(seeds)}
if __name__=='__main__':
    loc,bl,ca=sys.argv[1:]
    r=score(loc,HERE/bl,HERE/ca)
    p=HERE/'audited';p.mkdir(exist_ok=True)
    (p/(loc+'.json')).write_text(json.dumps(r,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(r,ensure_ascii=False))
