"""Independent primary count and exploratory context analyses, after unlocking."""
from score2 import paired_ci,effect
from data2 import *
import csv
from collections import Counter
n=Counter()
ids=set()
for v in csv.DictReader((OUT/'paired.csv').open(encoding='utf-8-sig')):
    s,l=int(v['seed']),int(v['layout'])
    assert s in SEEDS and 0<=l<4096 and (s,l)not in ids
    ids.add((s,l))
    n.update([int(v['full4'])*10+int(v['open4'])])
assert len(ids)==65536
scores=load(OUT/'scores.json')
main=scores['contrasts']['full4-open4']
assert n[1]==main['lost'] and n[10]==main['saved']
assert n[11]+n[10]==scores['panels']['full4']['wins'] and n[11]+n[1]==scores['panels']['open4']['wins']
def outcome(s,k):
    d=OUT/'held'/str(s)
    f=load(d/'report.json')['traces'][k]['file']
    with np.load(d/f)as data:
        return (data['actions'][:,:,0]==15).any(0).astype(np.int16)
def mat(k):return np.stack([outcome(s,k) for s in SEEDS])
raw=mat('full4')-mat('open4')
assert int((raw==1).sum())==n[10] and int((raw==-1).sum())==n[1]
assert paired_ci({'main':raw})['main']==main['ci']
tactics=np.mean([mat(f'proposal_full{i}')-mat(f'full{i-1}')for i in (2,3,4)],axis=0)
stat=effect(tactics,paired_ci({'m':tactics})['m'])
context=contexts(np.load(OUT/'test.npy'))
deltas={i:mat(f'full{i}_l10')-mat(f'full{i}_s10')for i in (2,4)}
cases={}
for c in range(8):
    d={str(k):v[:,context==c]for k,v in deltas.items()}
    d['change']=d['4']-d['2']
    intervals=paired_ci(d)
    cases[str(c)]={k:effect(x,intervals[k]) for k,x in d.items()}
print('primary',n,'stat',stat,'case6',cases['6'])
save_json(OUT/'posthoc.json',dict(primary_counts={str(k):v for k,v in n.items()},matched_vs_stat=stat,cell_local_over_s10=cases))
