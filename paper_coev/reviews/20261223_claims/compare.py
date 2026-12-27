"""Secondary analyses on locked P1/P4 runs. No training or model selection."""
import csv
from score4 import W, SEEDS, np, sha, load, bootstrap, summarize, Path, save_json

out = Path(__file__).resolve().parent
p1 = W.parent / 'craft_coop_p1'
p1_rows = list(csv.DictReader((p1/'reversal.csv').open(encoding='utf-8-sig')))
assert len(p1_rows)==16
res = {'note':'All additional contrasts are descriptive, post hoc, not primary endpoints.'}
for phase in ('base','joint'):
    x = {k: [] for k in ('pre','adaptive','empirical_best')}
    for row in p1_rows:
        d = p1/'reversal'/row['seed']
        rec = load(d/'record.json')
        perf = {}
        for role in ['table','timber','quarry']:
            key=phase+'_'+role
            f=d/(key+'.npz')
            assert sha(f)==rec['rows'][key]['sha']
            with np.load(f)as data:
                won=data['events'][:,3]<=10
                assert len(won)==4096 and np.array_equal(won,(data['actions'][:,:,0]==15).any(0))
            perf[role]=int(won.sum())
            assert perf[role]==int(row[key])
        for k in ['pre','adaptive']:
            x[k].append(perf[row[k]])
        x['empirical_best'].append(max(perf.values()))
    res[phase]={k:dict(wins=sum(v),ties_for_best=sum(a==b for a,b in zip(v,x['empirical_best'])),
                     avg_gap_pp=round((sum(x['empirical_best'])-sum(v))*100/(4096*len(v)),4)) for k,v in x.items()}
for panel in ['id','ood']:
    scores=load(W/'scores.json')[panel]
    traces={k:[] for k in ['full4','late4','open4','matched4','yoked4']}
    for s in SEEDS:
        p=W/'held'/str(s)/panel
        idx=load(p/'index.json')
        assert idx['stamp']==sha(W/'sealed.json')
        first=None
        for k in traces:
            rec=idx['traces'][k]
            f=p/rec['file']
            assert sha(f)==rec['sha']
            with np.load(f) as z:
                a=z['actions']
                st=z['states']
                if first is None:first=st[0]
                assert np.array_equal(first,st[0])
                y=st[-1,:,22].astype(int)
                assert np.array_equal(y,(a[:,:,0]==9).any(0))
                assert int(y.sum())==rec['wins']
            traces[k].append(y)
    y={k:np.stack(v) for k,v in traces.items()}
    assert all(a.shape==(16,2048) and int(a.sum())==scores['wins'][k] for k,a in y.items())
    pairs=[('full','open'),('full','late'),('late','open'),('matched','open'),('matched','yoked'),('full','matched')]
    diffs={a+'-'+b:y[a+'4']-y[b+'4'] for a,b in pairs}
    assert np.array_equal(diffs['full-open'],diffs['full-late']+diffs['late-open'])
    ci=bootstrap(diffs,panel)
    res[panel]={k:summarize(z,ci[k],False) for k,z in diffs.items()}
    assert res[panel]['full-open']['net']==scores['contrasts']['open']['net']
    assert res[panel]['full-late']['net']==scores['contrasts']['late']['net']
rows=list(csv.DictReader((W/'individual.csv').open(encoding='utf-8-sig')))
res['strict_sign_flip']=[(r['seed'],r['name'],int(r['old_contribution']),int(r['updated_contribution'])) for r in rows if int(r['old_contribution'])*int(r['updated_contribution'])<0]
print('P1',res['base'],res['joint'])
print('post hoc',res['strict_sign_flip'])
for panel in ('id','ood'):
    for k,v in res[panel].items():print(panel,k,v['pp'],v['ci95'],v['saved'],v['lost'],v['positive'],v['negative'])
save_json(out/'secondary.json',res)
