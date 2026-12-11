"""Read completed native receipts, verify paired evidence, and score by independent seed blocks."""
import argparse,hashlib,json,math,random,statistics
from collections import Counter
from pathlib import Path
HERE=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def stream(folder):
    for p in sorted(folder.glob('[0-9]*')):
        finish=p/'completion.json'
        if finish.exists():
            receipt=read(finish);d=p/str(receipt['attempt'])
            assert sha(d/'result.json')==receipt['sha']
            r=read(d/'result.json');e=r['episode']
            assert e['complete'] and e['balance_audit']['passed']
            assert r['trace_sha']==sha(d/'trace.jsonl.gz') and e['replay_sha256']==sha(d/'episode.SC2Replay')
            yield e['sc2_seed'],e['scenario_sha256'],e['initial_state_sha256'],e['outcome']
        elif (p/'result.json').exists():
            r=read(p/'result.json')
            if 'trace_sha' in r:
                assert r['errors']==0 and r['version'].startswith('4.10')
                assert r['trace_sha']==sha(p/'trace.json.gz') and r['replay_sha']==sha(p/'episode.SC2Replay')
            else:
                assert r['trace']==sha(p/'trace.gz') and r['replay']==sha(p/'episode.SC2Replay')
            yield r['seed'],r['scenario'],r['initial'],r['outcome']
def wilson(w,n):
    r=w/n;z=1.95996398454;z2=z*z
    center=(r+z2/2/n)/(1+z2/n);bw=z*math.sqrt(r*(1-r)/n+z2/(4*n*n))/(1+z2/n)
    return [center-bw,center+bw]
def measure(pairs):
    n=len(pairs);a=Counter(r[0] for r in pairs);b=Counter(r[1] for r in pairs)
    diffs=[int(y=='win')-int(x=='win') for x,y in pairs];g=diffs.count(1);l=diffs.count(-1);disc=g+l
    bootstrap=random.Random(91097)
    # Multinomial paired bootstrap through sampling iid complete openings.
    samples=sorted(sum(bootstrap.choices(diffs,k=n))/n for _ in range(2000))
    return dict(n=n,reference=dict(a),candidate=dict(b),rate=b['win']/n,wilson95=wilson(b['win'],n),
        gains=g,losses=l,paired_delta=(g-l)/n,paired_bootstrap95=[samples[49],samples[1949]],
        exact_p=min(1.,2*sum(math.comb(disc,i) for i in range(min(g,l)+1))/2**disc))
def audit(race,splits,a,b,starts):
    left=[];right=[]
    for split in splits:
        base=HERE/race/'games'/split
        refdir=base/a
        if race=='protoss' and a=='protected_quorum' and split.startswith('hold'):
            reference=read(HERE/race/'round2_previous_reference.json')
            location=reference['copies'][split];assert a==reference['arm']
            manifests=HERE/race/'manifests'
            assert sha(manifests/(split+'.json'))==sha(manifests/(location['dest']+'.json'))==location['sha']
            refdir=base.parent/location['dest']/a
        left.extend(stream(refdir));right.extend(stream(base/b))
    l={x[0]:x for x in left};r={x[0]:x for x in right}
    want={s+i for s in starts for i in range(100)}
    assert set(l)==set(r)==want and len(l)==len(left)==len(right)==300 and len({x[1] for x in left})==300
    for seed in want:
        assert l[seed][:3]==r[seed][:3]
        assert l[seed][3] in ('win','loss','draw') and r[seed][3] in ('win','loss','draw')
    groups={str(s):measure([(l[j][3],r[j][3]) for j in range(s,s+100)]) for s in starts}
    total=measure([(l[j][3],r[j][3]) for j in sorted(want)])
    return dict(race=race,reference=a,challenger=b,blocks=groups,overall=total)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('race');ap.add_argument('reference');ap.add_argument('candidate');ap.add_argument('first_seed',type=int);ap.add_argument('splits',nargs='+');p=ap.parse_args()
    v=audit(p.race,p.splits,p.reference,p.candidate,[p.first_seed+i*1000 for i in range(3)])
    folder=HERE/'audited';folder.mkdir(exist_ok=True)
    incumbent={'terran':'champ','zerg':'forecast','protoss':'giant_cover_switch'}[p.race]
    comparison='' if p.reference==incumbent else '_vs_'+p.reference
    dest=folder/(p.race+'_'+p.candidate+'_'+str(p.first_seed)+comparison+'.json')
    dest.write_text(json.dumps(v,indent=2)+'\n')
    print(dest,v['overall'])
