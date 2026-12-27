"""Read-only reanalysis of held-out results. Writes only next to this script. Needs NumPy."""
import csv, hashlib, json
from pathlib import Path
from collections import Counter
import numpy as np
OUT=Path(__file__).resolve().parent
R=OUT.parents[1]/'runs'
P9=R/'bicoskill_p9'
P12=R/'smac_p12'
def load(f):
    return json.loads(f.read_text())
def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()
def write(name, rows):
    with (OUT/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
result={}
def summary(name,rows):
    a=Counter(v[0] for v in rows)
    result[name]={k:dict(n=n,saved=sum(g==k and d==1 for g,d in rows),lost=sum(g==k and d==-1 for g,d in rows),net=sum(d for g,d in rows if g==k))for k,n in sorted(a.items())}
def craft():
    base=P9/'craft'
    rows=[]
    for i in range(12):
        s=32101+i
        def read(k):
            f=base/'held'/str(s)/'id'/(k+'.npz')
            r=load(f.with_suffix('.json'))
            assert sha(f)==r['sha'] and r['stamp']==sha(base/'sealed.json')
            with np.load(f) as z:return z['states'], z['actions']
        x,a=read('11');y,b=read('open')
        assert x.shape==y.shape==(19,2048,57) and np.array_equal(x[0],y[0])
        def first(mask):return np.where(mask.any(0),mask.argmax(0),-1)
        u,v=first(x[:,:,18]>0),first(y[:,:,18]>0)
        t=first((a!=b).any(-1))
        for q in range(len(t)):
            e,h=int(u[q]),int(v[q])
            win,ctrl=int(x[-1,q,22]),int(y[-1,q,22])
            rows.append(dict(seed=s,layout_index=q,F=win,open=ctrl,delta=win-ctrl,
                 iron_F=e,iron_open=h,both=min(e,h)>=0,same_time=e==h and e>=0,first_act_diff=int(t[q]),
                 identical_until_both_iron=e==h and e>=0 and (t[q]<0 or t[q]>=e),
                 extra_F=int(x[:,q,56].max()>1),extra_open=int(y[:,q,56].max()>1)))
    assert [sum(r[k]for r in rows)for k in ['F','open']]==[22999,21481]
    summary('craft_both_iron',[(str(x['both']),x['delta'])for x in rows])
    summary('craft_iron_time',[(('same_pre_actions' if x['identical_until_both_iron'] else 'different_pre_actions_same_time')if x['same_time']else ('both_different_time'if x['both']else 'other'),x['delta'])for x in rows])
    summary('craft_loser_extra_wood',[(str(bool(x['extra_open'] if x['F'] else x['extra_F'])),x['delta'])for x in rows if x['delta'] and x['both']])
    write('craft_pairs',rows)

def smac():
    base=P9/'smac';rows=[]
    for s in range(31101,31119):
        d=base/'held'/str(s)/'id'
        def link(x):return any(r[0]==5 and 0<=r[12]<=6 for r in x['trace'])
        def kill(x):return next((r[0]==5 for r in x['trace'] if r[19]>0),False)
        x,y=[load(d/(k+'.json')) for k in ['11','open']]
        assert x['stamp']==y['stamp']==sha(base/'sealed.json')
        for f,o in zip(x['episodes'],y['episodes'],strict=True):
            assert f['initial_state_hash']==o['initial_state_hash'] and f['seed']==o['seed']
            rows.append(dict(seed=s,layout=f['seed'],vanguard=f['vanguard'],far=f['far'],F=f['win'],open=o['win'],delta=f['win']-o['win'],
                             link_F=link(f),link_open=link(o),intact_F=kill(f),intact_open=kill(o)))
    assert [sum(r[k]for r in rows)for k in ['F','open']]==[980,782]
    for k in ['link','intact']:
        summary('smac_'+k,[(str(int(v[k+'_F']))+str(int(v[k+'_open'])),v['delta'])for v in rows])
    summary('smac_vanguard',[(v['vanguard'],v['delta'])for v in rows])
    write('smac_pairs',rows)

def waves():
    arms=['11','open','00','01','10','ppo','ippo','base','noD','noT','neither']
    counts={};rows=[];seen={};physical=0
    stamp=sha(P12/'sealed.json')
    for tag,n in [('id',120),('ood',60)]:
        counts[tag]=Counter()
        for s in range(32101,32107):
            data={}
            for arm in (arms if tag=='id' else arms[:8]):
                rec=load(P12/'held'/str(s)/tag/(arm+'.json'))
                assert rec['stamp']==stamp and rec['seed']==s
                physical+=len(rec['episodes'])
                es=data[arm]=rec['episodes'][:n]
                assert len(es)==n
                for j,e in enumerate(es):
                    assert e['seed']==(27100000 if tag=='id' else 27200000)+j
                    assert e['initial_state_hash']==seen.setdefault((tag,j),e['initial_state_hash'])
                    assert e['win'] in (0,1)
                    counts[tag][arm]+=e['win']
                    if tag=='id':assert e['w2_tick']>0
            if tag!='id':continue
            for arm in ['noD','open','noT']:
                for x,y in zip(data['11'],data[arm],strict=True):
                    t=next((t for t,(a,b) in enumerate(zip(x['trace'],y['trace']))if a[9:14]!=b[9:14]),-1)
                    assert (x['trace'][:t] == y['trace'][:t]) if t>=0 else (x['trace']==y['trace'] and x['win']==y['win'])
                    # w2_tick is incremented after the action that triggers spawning.
                    assert x['trace'][x['w2_tick']-1][-1]==1 and x['trace'][x['w2_tick']-2][-1]==0
                    phase='same' if t<0 else 'pre' if t<x['w2_tick'] else 'post'
                    rows.append(dict(seed=s,layout=x['seed'],compare=arm,F=x['win'],ctrl=y['win'],delta=x['win']-y['win'],
                              tick=t,phase=phase,wave_F=x['w2_tick'],wave_ctrl=y['w2_tick'],
                              n_F=x['alive_at_w2'],n_ctrl=y['alive_at_w2'],kills_F=x['w1_kills_at_w2']))
    assert physical==10992 and counts['id']['11']==405 and counts['id']['open']==450
    result['p12_wins']=counts
    for arm in ['noD','open','noT']:
        r=[x for x in rows if x['compare']==arm]
        summary('waves_'+arm,[(v['phase'],v['delta'])for v in r])
        summary('waves_4alive_'+arm,[(str(int(v['n_F']>=4))+str(int(v['n_ctrl']>=4)),v['delta'])for v in r])
        result['wave_delta_by_team_'+arm]=[sum(v['delta']for v in r if v['seed']==s)for s in range(32101,32107)]
    result['waves_F']={'tick30':sum(x['wave_F']==30 for x in r),'wave1_clear':sum(x['kills_F']==3 for x in r)}
    write('wave_pairs',rows)

def exchange():
    rows=[]
    for domain in ['craft','smac']:
        start,n=(32101,12) if domain=='craft' else (31101,18)
        for s in range(start,start+n):
            d=P9/domain/str(s)
            first=load(d/'init1.json')
            bank={h['name']for h in first['bank']}
            plans=[load(d/'plans'/(k+'.json'))for k in ['joint2','open2']]
            a,b=[load(d/(k+'.json'))for k in ['112','open2']]
            assert a['parent']==b['parent']=='init1'
            for p,r in zip(plans,[a,b]):
                assert all(v['name'] in bank for k in ['route','revise_gate']for v in p[k])
                assert r['bank']==first['bank']+p['invent']
                assert all(r['tactics'][k]==p[k] for k in ['route','revise_gate','priority'])
            row=dict(domain=domain,seed=s,old=len(bank),F_new=len(plans[0]['invent']),open_new=len(plans[1]['invent']),
                     F_priority=len(plans[0]['priority']),open_priority=len(plans[1]['priority']))
            # These probes were observed during planning. They are not held-out endpoints.
            if domain=='smac':
                aa,bb=[v['dev'] for v in (a,b)]
                for x,y in zip(aa,bb):
                    assert (x['seed'],x['initial_state_hash'])==(y['seed'],y['initial_state_hash'])
                paired=[(x['win'],y['win']) for x,y in zip(aa,bb) if 'win' in x and 'win' in y]
            else:
                data=[]
                for k,record in [('112',a),('open2',b)]:
                    f=d/(k+'_dev.npz')
                    assert sha(f)==record['devsha']
                    with np.load(f) as z:x=z['states']
                    assert x.shape==(19,1024,57) and x[-1,:,22].sum()==record['dev']['wins']
                    data.append(x)
                assert np.array_equal(data[0][0],data[1][0])
                paired=list(zip(data[0][-1,:,22].astype(int),data[1][-1,:,22].astype(int)))
            row.update(dev_n=len(paired),dev_FF=int(sum(x for x,y in paired)),dev_OO=int(sum(y for x,y in paired)))
            rows.append(row)
    write('exchange',rows)
    result['exchange']={k:{h:sum(x[h]for x in rows if x['domain']==k)for h in ['F_new','open_new','dev_n','dev_FF','dev_OO']}for k in ['craft','smac']}
if __name__=='__main__':
    craft();smac();waves();exchange()
    (OUT/'summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=1,default=int))
    print((OUT/'summary.json').read_text())
