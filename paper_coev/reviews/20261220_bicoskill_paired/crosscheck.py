"""Independent read-out. Access terminal files only after the entire locked test has completed."""
from pathlib import Path
from collections import Counter,defaultdict
import json,sys,csv,hashlib
import orjson

HERE=Path(__file__).resolve().parent
read=lambda p:orjson.loads(p.read_bytes())
hashbytes=lambda b:hashlib.sha256(b).hexdigest()
def dist(a,b):
    assert len(a)==len(b)
    saved=sum(x>y for x,y in zip(a,b))
    lost=sum(y>x for x,y in zip(a,b))
    return dict(wins=sum(a),ref=sum(b),saved=saved,lost=lost,net=saved-lost,n=len(a))

def close(trace):
    previous=None
    near=handoff=parallel=False
    owner={}
    for t,f in enumerate(trace[:-1]):
        r=f['roles']
        parallel |= '2' in r and '3' in r
        if previous:
            handoff |= any((p,q) in [('2','3'),('3','2')] for p,q in zip(previous,r,strict=True))
        for j,k in enumerate(r):
            if k in ('2','3'):owner[k,j]=t
        for j,k in enumerate(r):
            if k in ('2','3'):
                near |= any(i!=j and q!=k and t-u<=4 for (q,i),u in owner.items())
        previous=r
    return dict(near=int(near),handoff=int(handoff),parallel=int(parallel))

def main(v,verify):
    assert v in (13,14)
    o=HERE.parents[1]/'runs'/f'bicoskill_v{v}_1m_s{(v-7)*1000+100}'
    lock=o/'test_lock.json'
    complete=read(o/'tests_complete.json')
    assert complete['sha']==hashbytes(lock.read_bytes())
    spec=read(lock)
    assert complete['n']==len(spec['jobs'])
    assert spec['dev_sha']==hashbytes((o/'dev_audit.json').read_bytes())
    hashes={}
    cases={}
    records={}
    contacts={}
    active_names={t['D'] for t in spec['index']['blind_512'].values()}
    for j in spec['jobs']:
        tag=j['tag']
        folder=o/'jobs'/tag
        receipt=read(folder/'ok.json')
        assert receipt['code']==0 and read(folder/'job.json')==j and j['kind']=='test'
        src=(folder/'result.json').read_bytes()
        assert hashbytes(src)==receipt['sha']
        hashes[tag]=receipt['sha']
        rec=orjson.loads(src)
        assert rec['job_sha']==receipt['job'] and all(x['strict_restart'] for x in rec['episodes'])
        panel=j['panel']
        index=tuple((x['case_id'],x['seed'],x['initial_state_hash']) for x in rec['episodes'])
        assert cases.setdefault(panel,index)==index and len(set(index))==len(index)
        values={}
        counts=Counter()
        for x in rec['episodes']:
            t=x['planner_telemetry']
            key=x['case_id']
            z=[t['skill_step_counts'].get(k,0) for k in '123']
            values[key]=(int(x['won']),x['ep_len'],t['actions_sha256'],*z)
            assert len(values[key][2])==64 and int(x['won']) in (0,1)
            if tag in active_names:
                counts.update(n=1,uses2=int(z[1]>0),uses3=int(z[2]>0),same=int(min(z[1:])>0))
                if min(z[1:])>0:counts.update(close(t['trace']))
        assert len(values)==rec['n'] and sum(v[0] for v in values.values())==rec['wins']
        if tag in active_names:contacts[tag]=counts
        records[tag]=values
        del src,rec,t,x
    assert len(hashes)==complete['n']
    out=dict(lock=complete['sha'],hashes=hashes,panels={},D_activity={},contacts={},sources={})
    for panel,seeds in spec['index'].items():
        data=defaultdict(list)
        distseed={}
        for s,idx in seeds.items():
            d={arm:[r[0] for r in records[tag].values()] for arm,tag in idx.items()}
            for arm,m in d.items():data[arm]+=m
            distseed[s]={ref:dist(d['D'],d[ref]) for ref in ['A','B','C','r1']}
            if panel=='blind_512':
                out['D_activity'][s]=contacts[idx['D']]
                root=o/'seeds'/f's{s}'/'decisions'
                c,q=[read(root/(arm+'_r3_job.json')) for arm in 'CD']
                info=read(root/'D_plan2.json')['history']
                out['sources'][s]=dict(same_pilots=c['pilots']==q['pilots'],
                    same_training=c['training']==q['training'],choice=info['choice'],
                    practice=info['selection'].get('practice'),final=read(root/'D_plan3.json')['history']['choice'])
        contrasts={f'D-{name}':dist(data['D'],w) for name,w in data.items()}
        if panel=='blind_512':
            for k in '23':
                for b in (f'constant{k}',f'direct{k}'):
                    contrasts[f'tree{k}-{b}']=dist(data['tree'+k],data[b])
                contrasts[f'probe{k}_both-probe{k}_add']=dist(data[f'probe{k}_both'],data[f'probe{k}_add'])
        out['panels'][panel]=dict(openings=len(cases[panel]),wins={k:sum(y) for k,y in data.items()},
                                  per_seed=distseed,contrasts=contrasts)
        print(panel,{k:sum(data[k]) for k in ('base','r1','A','B','C','D')},contrasts['D-A'],flush=True)
    print('D-trace',dict(sum(out['D_activity'].values(),Counter())))
    if verify:
        assert all((o/f).read_text().strip()=='0' for f in ('launch.exit','main.exit'))
        res=read(o/'results.json')
        assert res['lock_sha']==complete['sha'] and res['incomplete_journals']==[]
        assert not res['supported'] or len(res['loop_seeds'])>=2
        for panel,d in out['panels'].items():
            r=res['panels'][panel]
            assert d['wins']==r['totals']
            for k,a in d['contrasts'].items():
                if k in r['stats']:
                    assert all(a[c]==r['stats'][k][c] for c in ('n','net','saved','lost'))
        seen=set()
        lookup={k:{x:(str(i),h) for x,i,h in group} for k,group in cases.items()}
        with (o/'paired.csv').open() as f:
            for r in csv.DictReader(f):
                p,s,a,k,t=[r[i] for i in ('panel','seed','arm','case','job')]
                assert spec['index'][p][s][a]==t and (p,s,a,k) not in seen
                assert (r['sc2_seed'],r['hash'])==lookup[p][k]
                seen.add((p,s,a,k))
                assert records[t][k]==(int(r['won']),int(r['length']),r['actions'],*[int(r[q]) for q in '123'])
        assert len(seen)==sum(len(cases[p])*len(a) for p,group in spec['index'].items() for a in group.values())
        out['verified']=dict(ledger_rows=len(seen),hash=hashbytes((o/'paired.csv').read_bytes()))
        print(out['verified'])
    name=f'v{v}_verified.json' if verify else f'v{v}_terminal.json'
    (HERE/name).write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')

if __name__=='__main__':main(int(sys.argv[1]),'--verify' in sys.argv)
