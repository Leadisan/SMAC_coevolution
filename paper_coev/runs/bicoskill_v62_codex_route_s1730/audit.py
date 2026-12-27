"""Reproduce paired comparisons from native, strictly restarted episodes."""
from pathlib import Path
import csv, json, math, hashlib, sys
from collections import Counter
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parents[2]))
from paper_coev.protocol import assert_paired, validate_panel
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def t(e):return e['planner_telemetry']
def f(e):return t(e)['opening_precall_features']
def allowed(e):
    x=f(e)
    return x['cell']=='spread_balanced' and not x['enemy_visible_t0'] and x['rare_count']==0
def won(e):return int(e['won'])
def pair(x,y):
    a=sum(won(e)>won(b) for e,b in zip(x,y,strict=True))
    b=sum(won(e)<won(c) for e,c in zip(x,y))
    n=a+b
    p=min(1.,sum(math.comb(n,k) for k in range(min(a,b)+1))*2/(2**n))
    return dict(n=len(x),wins=sum(map(won,x)),ref=sum(map(won,y)),saved=a,lost=b,net=a-b,
        pp=round(100*(a-b)/len(x),3) if x else None,p_two_sided=round(p,8),
        hashes_changed=sum(t(e)['actions_sha256']!=t(b)['actions_sha256'] for e,b in zip(x,y)))
def summary(rows):
    return dict(wins={k:sum(map(won,v)) for k,v in rows.items()},n=len(next(iter(rows.values()))),
                contrasts={a+' vs '+b:pair(rows[a],rows[b]) for a in rows for b in rows if a!=b})
def check_equal_inputs(d,pan):
    ref=next(iter(d.values()))
    for name,x in d.items():
        assert_paired(ref,x)
        assert x['panel_sha256']==pan['sha256'] and x['n']==len(pan['cases'])
        eps=x['episodes']
        assert x['wins']==sum(map(won,eps)) and x['outcomes']==list(map(won,eps))
        assert sum(x['steps'].values())==sum(e['ep_len'] for e in eps)
        for c,e,r in zip(pan['cases'],eps,ref['episodes'],strict=True):
            assert c['case_id']==e['case_id'] and c['seed']==e['seed']
            assert f(e)==f(r) and t(e)['actions_sha256']
def main():
    p=read(D/'protocol.json')
    for path,h in p['checks'].items():assert sha(path)==h
    panel=validate_panel(read(D/'panels/fresh_60.json'))
    assert panel['sha256']==p['panel'] and len(panel['cases'])==60
    d={k:read(D/(k+'.json')) for k in ['adaptive','inverse','GEN']}
    check_equal_inputs(d,panel)
    for v in d.values():assert v['protocol_sha256']==sha(D/'protocol.json')
    folders={v['journal'] for v in d.values()}
    assert len(folders)==1
    folder=D/next(iter(folders))
    logs=list(folder.glob('worker_*.steps'))
    assert len(logs)==20
    ledger=Counter(line for path in logs for line in path.read_text().splitlines())
    assert dict(ledger)=={'test_eval ok':sum(sum(v['steps'].values()) for v in d.values())}
    assert read(folder/'counts.json')['test_eval']==ledger['test_eval ok']
    a,i,g=[d[k]['episodes'] for k in ['adaptive','inverse','GEN']]
    groups={'adaptive':a,'fixed_AB':[],'fixed_Rally_AB':[],'GEN':g,'Rally_or_GEN':[]}
    details=[]
    for u,v,z in zip(a,i,g):
        yes=allowed(u)
        rally,base=(u,v) if yes else (v,u)
        assert 'rally_team_dv' not in t(base)['skills_triggered']
        assert not t(z)['skills_triggered']
        groups['fixed_AB'].append(base)
        groups['fixed_Rally_AB'].append(rally)
        groups['Rally_or_GEN'].append(rally if yes else z)
        details.append(dict(case_id=u['case_id'],seed=u['seed'],cell=f(u)['cell'],seen=f(u)['enemy_visible_t0'],
            colossi=f(u)['rare_count'],allow_rally=int(yes),rally_fired=int('rally_team_dv' in t(u)['skills_triggered']),
            adaptive_skills='/'.join(t(u)['skills_triggered']),adaptive=won(u),inverse=won(v),
            fixed_AB=won(base),fixed_Rally_AB=won(rally),GEN=won(z),Rally_or_GEN=won(groups['Rally_or_GEN'][-1])))
    # Exploratory replay of the pre-existing V6.2 statistical rule, without any fitting on this test.
    lock=read(D.parent/'bicoskill_v62_coev_s1720/test_lock.json')['plans']
    clean=lambda rules:[{k:v for k,v in rule.items() if k!='rule_id'} for rule in rules]
    stat=clean(lock['p1_stat_context']['rules'])
    assert stat[0]['when']['require_no_enemy_t0']
    stat[0]['when']['require_no_enemy_t0']=False
    assert stat==clean(lock['p1_fixed_rally_ab']['rules'])
    groups['Stat_no_enemy']=[b if f(b)['enemy_visible_t0'] else r
                              for b,r in zip(groups['fixed_AB'],groups['fixed_Rally_AB'])]
    for detail,e in zip(details,groups['Stat_no_enemy']):detail['Stat_no_enemy']=won(e)
    result=dict(protocol_sha=sha(D/'protocol.json'),panel_sha=panel['sha256'],ledger=ledger,
        n_rally_admitted=sum(e['allow_rally'] for e in details),n_rally_fired=sum(e['rally_fired'] for e in details),
        cells=Counter(e['cell'] for e in details),all=summary(groups),direct_inverse_wins=sum(map(won,i)),
        paths=Counter(e['adaptive_skills'] for e in details),
        condition={str(b):summary({k:[e for e in v if allowed(e)==b] for k,v in groups.items()}) for b in [True,False]})
    with (D/'episodes.csv').open('w',newline='') as h:
        writer=csv.DictWriter(h,fieldnames=list(details[0]))
        writer.writeheader()
        writer.writerows(details)
    (D/'summary.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    print(result['cells'],result['n_rally_admitted'],result['n_rally_fired'],result['paths'],ledger)
    print(result['all']['wins'])
    for key,v in result['all']['contrasts'].items():
        if key.startswith(('adaptive vs','Rally_or_GEN vs GEN')):print(key,v)
    print([v['wins'] for v in result['condition'].values()])
if __name__=='__main__':main()

