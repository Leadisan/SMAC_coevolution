"""Offline P8 check. Read the sealed run and write results only beside this file."""
import csv,hashlib,json
from collections import Counter
from pathlib import Path
import numpy as np

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[2]
Z=ROOT/'paper_coev/runs/smac_p8'
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def save(p,data):
    (OUT/p).write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
def table(p,data):
    with (OUT/p).open('w',encoding='utf-8-sig')as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)

SEEDS=list(range(30101,30109))
BLOCKS=[[0,3,6],[1,4,7],[2,5]]
METHODS=['00','01','10','11','open','ppo']
STAGES={k:k+'3'for k in METHODS}
STAGES.update(base='base',noT='113',noD='113',neither='113')
def boot(X,n):
    # Sample row and column *indices*, then average each resampled paired difference directly.
    rng=np.random.default_rng(301108)
    def draw(groups):
        return np.hstack([rng.choice(g,(200,len(g)),replace=True)for g in groups])
    draws=[]
    for i in range(100):
        seed=draw(BLOCKS)
        pos=draw([np.arange(k,n,4) for k in range(4)])
        draws.append(X[:,seed[:,:,None],pos[:,None,:]].mean((2,3)))
    return np.percentile(np.concatenate(draws,axis=1),[2.5,97.5,2.5/6,100-2.5/6],axis=1).T*100
def attempts(d):
    data=Counter(); phases=Counter();tokens=Counter();seen=[]
    for folder in sorted(d.glob('3*/calls/*/try_*')):
        f=folder/'result.json'
        if not f.is_file():data['unfinished']+=1;continue
        rec=read(f)
        assert sha(folder/'prompt.txt')==rec['prompt_sha256']
        if rec['status']=='complete':
            assert rec['model_requested']==rec['model_reported']=='gemini-4-neon-high'
            assert sha(folder/'events.jsonl')==rec['events_sha256']
            assert rec['response_sha256']==digest(read(folder/'response.json'))
            events=[json.loads(t) for t in (folder/'events.jsonl').read_text().splitlines()]
            assert {e['step_update']['step_type']for e in events if 'step_update'in e}=={'user_input','agent_response','finish'}
            assert events[0]['init']['model']==rec['model_reported']
            assert events[-1]['result']['usage']==rec['usage']
            seen.append(rec['conversation_id'])
            phases[folder.parent.name]+=1;tokens.update(rec['usage']);data['complete']+=1
        elif 'RESOURCE_EXHAUSTED' in (folder/'stderr.txt').read_text():data['quota']+=1
        else:data[rec['error_type']]+=1
    assert len(set(seen))==len(seen)
    return dict(attempts=sum(data.values()),status=data,phases=phases,accepted_usage=tokens)

def stages():
    for m in Z.glob('*.sha256'):
        for row in m.read_text().splitlines():
            h,f=row.split(maxsplit=1);assert sha(ROOT/f)==h,f
    for k in ['coach','play','train','blind','final']:assert (Z/'logs'/(k+'.exit')).read_text().strip()=='0'
    sealed=read(Z/'sealed.json')
    assert sealed['analysis']==sha(Z/'analysis.sha256') and sealed['requests']==sha(Z/'requests.json')
    assert len(sealed['stages'])==120 and len(read(Z/'requests.json'))==56
    seen=set();info=[];old=0;transitions=[];zero=[]
    for s in SEEDS:
        d=Z/str(s)
        keys=['base','init1','ppo1']+[a+str(i) for i in (2,3)for a in METHODS]
        for k in keys:
            f=d/(k+'.json');x=read(f)
            assert sealed['stages'][f'{s}/{k}']==sha(f)
            assert [e['initial_state_hash']for e in x['dev']]==sealed['dev']
            if k=='base':continue
            model=d/(k+'.pt')
            assert sha(model)==x['ck']
            old+=model.stat().st_mtime<(Z/'train.sha256').stat().st_mtime
            parent=read(d/(x['parent']+'.json'))
            assert x['parent_model']==parent['ck']
            assert len(x['ledger'])==12 and all(v['steps']==512 and len(v['updates'])==4 for v in x['ledger'])
            seen.update(e['initial_state_hash'] for e in x['training_resets'])
            assert len(x['bank'])<=3*int(k[-1]) and all(len(v['features'])<=4 for v in x['bank'])
            for v in x['skill_loo'].values():
                assert v['delta_near']+v['delta_far']==v['delta_total']==v['saved']-v['lost']
            n=len(parent['bank']);col=sum(len(v['features'])for v in parent['bank'])
            used=changed=0
            for j,h in enumerate(x['bank'][n:],n):
                m=col+len(h['features']);changed+=int(any(float(v)>0 for v in x['weight_update'][col:m]));col=m
                used+=int(x['usage'][j][1]>0)
                if not x['usage'][j][1] and k in ('init1','112','113'):
                    zero.append((s,k,h['name']))
            assert col==len(x['weight_update'])
            gates={t['name']:t['gate'] for t in parent['tactics']['revise_gate']}
            original={t['name']:t['gate']for t in parent['bank']}
            edits=x['tactics']['revise_gate']
            new_edits=[t for t in edits if t['gate']!=gates.get(t['name'],original[t['name']])]
            shaped=sum(original[t['name']]!=t['gate'] and next(z for z in x['bank']if z['name']==t['name'])['reward'].strip() not in ['0','0.0'] for t in edits)
            if k in ('112','113'):
                nextg={**original,**{g['name']:g['gate']for g in edits}}
                for name,loo in parent['skill_loo'].items():
                    before=gates.get(name,original[name])
                    transitions.append(dict(seed=s,source=x['parent'],node=k,name=name,**loo,
                        opposite=int(loo['delta_near']*loo['delta_far']<0),
                        changed=int(nextg[name]!=before),old_gate=before,new_gate=nextg[name]))
            info.append(dict(seed=s,node=k,dev_wins=sum(v['win']for v in x['dev']),steps=sum(v['steps']for v in x['ledger']),
                library=len(x['bank']),new=len(x['bank'])-n,exposed=used,updated=changed,revise=len(edits),different_prev=len(new_edits),
                nonzero_reward_revised=shaped,loo=len(x['skill_loo']),loo_games=len(x['skill_loo'])*32,
                loo_opposite=sum(t['delta_near']*t['delta_far']<0 for t in x['skill_loo'].values())))
    assert sorted(seen)==sealed['training_hashes'] and seen.isdisjoint(sealed['dev'])
    table('nodes.csv',info)
    table('revisions.csv',transitions)
    return dict(unexposed=zero,prior_skill_checks=len(transitions),
                opposite=sum(v['opposite']for v in transitions),
                opposite_changed=sum(v['opposite']*v['changed']for v in transitions),
                other_changed=sum((1-v['opposite'])*v['changed']for v in transitions),
                stages=len(sealed['stages']),pre_manifest_weights=old,training_starts=len(seen),
                by_node={k:{col:sum(x[col]for x in info if x['node']==k)for col in list(info[0])[2:]}for k in keys[1:]})

def outcomes():
    sealed=read(Z/'sealed.json');stamp=sha(Z/'sealed.json')
    seen=set(sealed['training_hashes']+sealed['dev'])
    with (Z/'episodes.csv').open(encoding='utf-8-sig')as f:rows=list(csv.DictReader(f))
    ix={(int(v['seed']),v['arm'],v['tag'],int(v['layout'])):v for v in rows}
    assert len(ix)==len(rows)==8640
    stored=read(Z/'outcomes.json')
    tab=[];arms=[];bys=[];filehashes={};endings=Counter()
    for tag,n,first in [('id',80,8210000),('ood',40,8310000)]:
        wins={};gold=None
        for a,k in STAGES.items():
            if tag=='ood' and a in ['noT','noD','neither']:continue
            wins[a]=v=np.zeros((8,n),int)
            for i,s in enumerate(SEEDS):
                f=Z/'held'/str(s)/tag/(a+'.json');report=read(f);filehashes[str(f.relative_to(Z))]=sha(f)
                assert (report['stamp'],report['seed'],report['tag'],report['variant'],report['k'])==(stamp,s,tag,a,k)
                stage=read(Z/str(s)/(k+'.json'))
                lib=stage['bank'];tac=stage['tactics']
                if a in ('neither','noT'):tac={'route':[],'priority':[],'revise_gate':[]}
                if a in ('neither','noD'):
                    initial=len(read(Z/str(s)/'init1.json')['bank'])
                    disabled=set()
                    for p in lib[initial:]:p['gate']='0';disabled.add(p['name'])
                    tac['revise_gate']=[q for q in tac['revise_gate']if q['name']not in disabled]
                assert digest(lib)==report['bank'] and digest(tac)==report['tactics']
                assert len(report['episodes'])==n
                hashes=[]
                for j,e in enumerate(report['episodes']):
                    assert e['seed']==first+j and e['vanguard']==['stalker','zealot'][j%2]
                    assert e['far']==(j%4>=2) and e['shift']==(tag=='ood')
                    hashes.append(e['initial_state_hash'])
                    r=ix.pop((s,a,tag,first+j))
                    assert int(r['win'])==e['win'] in (0,1) and r['initial']==hashes[-1]
                    assert int(r['ticks'])==len(e['trace']) and 0<len(e['trace'])<=200
                    v[i,j]=e['win'];endings[str((e['win'],e['trace'][-1][19]))]+=1
                if gold is None:
                    assert len(set(hashes))==n and seen.isdisjoint(hashes)
                    gold=hashes;seen.update(hashes)
                assert hashes==gold
                bys.append(dict(panel=tag,arm=a,seed=s,init=[8100,8200,8300][i%3],wins=int(v[i].sum()),games=n))
            base=stored[tag]['totals'][a]
            assert v.sum(1).tolist()==base['by_seed'] and int(v.sum())==base['wins']
            f=lambda col:int(v[:,col].sum())
            arms.append(dict(panel=tag,arm=a,wins=int(v.sum()),games=int(v.size),percent=round(v.mean()*100,6),
                near=f(np.arange(n)%4<2),far=f(np.arange(n)%4>=2),stalker=f(slice(0,None,2)),zealot=f(slice(1,None,2)),
                **{name:f(slice(j,None,4))for j,name in enumerate(['stalker_near','zealot_near','stalker_far','zealot_far'])}))
        for g in BLOCKS:assert (wins['base'][g]==wins['base'][g[0]]).all()
        diffs={label:wins['11']-wins[a] for label,a in zip(['gain','D_given_T','T_given_D','feedback','ppo'],['00','10','01','open','ppo'])}
        diffs['interaction']=wins['11']+wins['00']-wins['10']-wins['01']
        if tag=='id':
            for name in ['noT','noD','neither']:diffs[name]=wins['11']-wins[name]
        limits=boot(np.stack(list(diffs.values())),n)
        for j,(label,d) in enumerate(diffs.items()):
            v=stored[tag]['primary'if j<6 else 'secondary'][label]
            assert abs(d.mean()*100-v['pp'])<1e-6
            lo,hi,low,high=limits[j]
            assert np.allclose([lo,hi],v['ci95'],atol=1e-6)
            adj=tag=='id' and j<6
            if adj:assert np.allclose([low,high],v['adjusted'],atol=1e-6)
            signs=d.sum(1);inter=label=='interaction'
            tab.append(dict(panel=tag,contrast=label,pp=round(d.mean()*100,6),ci_low=round(lo,6),ci_high=round(hi,6),
                bonf_low=round(low,6)if adj else '',bonf_high=round(high,6)if adj else '',
                saved=int((d>0).sum())if not inter else '',lost=int((d<0).sum())if not inter else '',
                plus=int((signs>0).sum()),minus=int((signs<0).sum()),**{f'init_{name}':round(d[block].mean()*100,6) for name,block in zip([8100,8200,8300],BLOCKS)}))
    assert not ix and len(filehashes)==136
    table('contrasts.csv',tab);table('panel.csv',arms);table('seeds.csv',bys)
    save('held_sha256.json',filehashes)
    return dict(files=len(filehashes),rows=len(rows),win_and_last_enemy_losses=endings)

if __name__=='__main__':
    results=dict(train=stages(),test=outcomes(),llm=attempts(Z),craft_llm=attempts(Z.parent/'craft_coop_p8'))
    save('checks.json',results)
    print(results['test'],results['llm'],results['craft_llm'])
