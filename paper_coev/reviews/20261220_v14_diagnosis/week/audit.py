"""Read archived outcomes only. No training, new rollouts, or changing any frozen file."""
import csv, hashlib, itertools, json, math, os
from collections import Counter, defaultdict
from pathlib import Path
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[k]="1"
import numpy as np

OUT=Path(__file__).resolve().parent
R=OUT.parents[2]/'runs'
P=R/'bicoskill_v5_p01_s1230'
F=R/'v52r_paired_1520'
J=R/'v52r_stage2_check_1530'
G=R/'bicoskill_v53_1m_s1530'
def read(f): return json.loads(f.read_bytes())
def sha(b): return hashlib.sha256(b).hexdigest()
def digest(x): return sha(json.dumps(x,sort_keys=True,separators=(',',':')).encode())
groups={}
check={}
panels={}
cohorts={}
def load(name,p):
    assert digest(p['cases'])==p['sha256'] and p['n_units']==5 and p['race']=='protoss'
    n=p['n_episodes']
    assert len(p['cases'])==n
    panels[name]=p
    cases=p['cases']
    cohorts[name]=dict(sc2={e['seed'] for e in cases},config={digest(e['reset_config']) for e in cases},
                       case={e['case_id'] for e in cases})
    assert all(len(v)==n for v in cohorts[name].values())
    groups[name]=dict(n=n,panel=p['sha256'],first_seed=cases[0]['seed'],last_seed=cases[-1]['seed'])
    check[name]={}
    print(name,n,flush=True)

def rows(name,x):
    p=panels[name]; assert x['panel_sha256']==p['sha256']
    assert x['outcomes']==[e['won'] for e in x['episodes']] and sum(x['outcomes'])==x['wins']
    a=[]
    for i,(c,e) in enumerate(zip(p['cases'],x['episodes'],strict=True)):
        assert c['case_id']==e['case_id'] and c['seed']==e['seed'] and e['strict_restart'] is True
        op=e['opening_regime']; cell=op['spawn_layout']+('_melee' if op['melee_count']>=3 else '_balanced')
        assert op['spawn_layout']==('compact' if op['max_ally_spread']<=5 else 'spread')
        assert op['melee_count']==c['reset_config']['team_gen']['ally_team'].count('zealot')
        tr=e['planner_telemetry']
        st=(e['initial_state_hash'],cell)
        assert check[name].setdefault(i,st)==st
        a.append((e['won'],tr['actions_sha256'],cell))
    return a

def record(name,arms,pairs):
    g=groups[name]
    g['per_arm']={}
    z=next(iter(arms.values()))
    counts=Counter(t[2] for t in z)
    g['cell_n']=counts
    for k,arr in arms.items():
        totals=Counter()
        for w,act,c in arr:totals[c]+=w
        g['per_arm'][k]=dict(wins=sum(totals.values()),per_cell=totals,
                            per_seed=list(map(int,np.array([v[0] for v in arr]).reshape(-1,g['n']).sum(1))))
    g['effects']={}
    for x,y in pairs:
        a,b=arms[x],arms[y]
        v=np.array([u[0]-w[0] for u,w in zip(a,b,strict=True)]).reshape(-1,g['n'])
        changed=sum(u[1]!=w[1] for u,w in zip(a,b))
        wins,losses=int((v>0).sum()),int((v<0).sum())
        d=dict(saved=wins,lost=losses,delta_pp=round(float(v.mean()*100),5),changed_actions=changed,
               by_seed=v.sum(1).tolist())
        if len(v)==1:
            n=wins+losses
            d['exact_p']=min(1,2*sum(math.comb(n,i) for i in range(min(wins,losses)+1))/2**n)
        else:
            rng=np.random.default_rng(20261220)
            samples=[]
            for _ in range(100):
                s=rng.integers(len(v),size=(200,len(v)))
                i=rng.integers(g['n'],size=(200,g['n']))
                samples.extend(v[s[:,:,None],i[:,None,:]].mean(axis=(1,2))*100)
            d['crossed_seed_case_95pp']=np.percentile(samples,[2.5,97.5]).round(3).tolist()
        g['effects'][x+'-'+y]=d

def holm(name,keys):
    e=groups[name]['effects']; best=0
    for k,n in zip(sorted(keys,key=lambda k:e[k]['exact_p']),range(len(keys),0,-1)):
        best=min(1,max(best,n*e[k]['exact_p']))
        e[k]['holm']=best

def previous():
    name='P1'; plans=read(P/'frozen_plans.json')['plans']
    panel=read(P/'frozen_panels.json')['panels']
    assert not {e['seed'] for e in panel['dev_measure_120']['cases']}&{e['seed'] for e in panel['dev_select_200']['cases']}
    load(name,panel['dev_select_200'])
    arms={}; counts={}; files={}
    for k,v in plans.items():
        ref=next(a for a,b in plans.items() if b==v and (P/f'evals/{a}.json').is_file())
        files[k]=ref
        x=read(P/f'evals/{ref}.json')
        arms[k]=rows(name,x)
        counts[k]=Counter(('+regroup' if tr['skill_beats'].get('regroup',0)>0 else 'direct')+'_'+tr['routed_combat_skill']
                          for tr in (e['planner_telemetry'] for e in x['episodes']))
    groups[name].update(files=files,actual_routing=counts)
    record(name,arms,[('measured_0',k) for k in arms if k!='measured_0']+
           [('measured_1',k) for k in ['prior_1','local_1','perm_1_1','perm_2_1']])
    holm(name,['measured_0-'+k for k in ['prior_0','perm_1_0','perm_2_0']])
    name='V52R'; lock=read(F/'test_lock.json')
    load(name,read(F/'panels/test.json'))
    arms={}; counts={}
    for k,v in lock['plans'].items():
        x=read(F/f'blind/{k}.json')
        assert x['lock_sha256']==sha((F/'test_lock.json').read_bytes())
        arms[k]=rows(name,x); counts[k]=Counter()
        for e,(_,_,cell) in zip(x['episodes'],arms[k]):
            t=e['planner_telemetry']; key=t['selected_sha256']
            assert t['opening_cell']==cell and v[cell]==key and not t['regroup_triggered']
            counts[k][key]+=1
    for h,path in lock['weights'].items():assert sha(Path(path).read_bytes())==h
    groups[name]['actual_checkpoint_counts']=counts
    record(name,arms,lock['primary']+[['fixed_route','fixed_latest'],['guided_latest','fixed_latest'],['guided_route','fixed_latest']])
    holm(name,['-'.join(p) for p in lock['primary']])
    iv=np.array([a[0]-b[0]-c[0]+d[0] for a,b,c,d in zip(*(arms[k] for k in ('guided_route','guided_latest','fixed_route','fixed_latest')))])
    rng=np.random.default_rng(20261220)
    samples=np.concatenate([rng.choice(iv,(500,len(iv))).mean(1)*100 for _ in range(100)])
    groups[name]['interaction']=dict(wins=int(iv.sum()),ci95=np.percentile(samples,[2.5,97.5]).round(3).tolist())
    name='R2'; p=read(J/'protocol.json'); load(name,read(J/'panels/r2.json'))
    assert set(counts['guided_route'])=={p['sources']['guided']['weight']}
    groups[name]['checkpoints']=p['sources']
    record(name,{k:rows(name,read(J/f'{k}.json')) for k in ('guided','fixed')},[('guided','fixed')])
    name='V53'; load(name,read(G/'panels/blind_300.json'))
    keys=['shared_r1','fixed_r7_latest','fixed_r7_route','guided_r7_global_best','guided_r7_route']
    record(name,{k:rows(name,read(G/f'blind/blind_300/{k}.json')) for k in keys},[(keys[-1],k) for k in keys[:-1]])

def current(n):
    name='V'+str(n)
    first=(n-7)*1000+100
    folder=R/f'bicoskill_v{n}_1m_s{first}'
    load(name,read(folder/'panels/blind_512.json'))
    alias={'r1':'r1','base':'base','precommit' if n==11 else 'A':'A','full' if n==11 else 'D':'D'}
    index=defaultdict(list)
    with (folder/'paired.csv').open() as f:
        for r in csv.DictReader(f):
            if r['panel']=='blind_512' and r['arm'] in alias:index[int(r['seed']),alias[r['arm']]].append(r)
    seeds=list(range(first,first+800,100)); assert len(index)==32
    arms=defaultdict(list); cache={}; hashes={}; bases=[]; initials=[]
    for s in seeds:
        for arm in ('base','r1','A','D'):
            csvrows=index[s,arm]; tag=csvrows[0]['job']
            assert tag.startswith(f's{s}_test_blind_512_')
            root=folder/'jobs'/tag; j=read(root/'job.json')
            if arm=='base':bases.append(j['base']['sha'])
            assert j['base']['sha']==bases[-1] and j['seed']==s and j['panel']=='blind_512' and j['kind']=='test'
            if arm=='r1':initials.append(next(iter(j['lib'].values()))['sha'] if j['lib'] else None)
            if tag not in cache:
                raw=(root/'result.json').read_bytes()
                receipt=read(root/'ok.json')
                assert receipt==dict(code=0,job=digest(j),sha=sha(raw))
                hashes[tag]=receipt['sha']; x=json.loads(raw)
                assert x['job_sha']==receipt['job']
                cache[tag]=rows(name,x)
                del x,raw
            for i,(item,r) in enumerate(zip(cache[tag],csvrows,strict=True)):
                assert r['job']==tag and r['case']==panels[name]['cases'][i]['case_id']
                assert r['hash']==check[name][i][0] and int(r['won'])==item[0] and r['actions']==item[1]
            arms[arm].extend(cache[tag])
    groups[name].update(seed_ids=seeds,base_weights=bases,r1_weights=initials,verified_receipts=hashes)
    record(name,arms,[('D','A'),('D','base'),('r1','base'),('D','r1'),('A','r1')])

if __name__=='__main__':
    previous()
    for ver in (11,12,13):current(ver)
    assert groups['V11']['base_weights']==groups['V12']['base_weights']==groups['V13']['base_weights']
    assert groups['V11']['r1_weights']==groups['V13']['r1_weights']
    for name in groups:
        cohorts[name]['initial']={v[0] for v in check[name].values()}
        for entry in groups[name]['per_arm'].values():
            entry['V52R_weighted_pct']=round(sum(entry['per_cell'][k]/groups[name]['cell_n'][k]*n
                                               for k,n in groups['V52R']['cell_n'].items())/3,4)
    overlap={a+'_'+b:{k:len(x&cohorts[b][k]) for k,x in cohorts[a].items()} for a,b in itertools.combinations(cohorts,2)}
    (OUT/'audit.json').write_text(json.dumps(dict(groups=groups,overlap=overlap),ensure_ascii=False,indent=2)+'\n')
