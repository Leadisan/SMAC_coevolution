"""Offline accounting and integrity checks. No planner, GPU or environment calls."""
import csv,collections,sys,hashlib
from contract import W,SEEDS9,read,save,sha,np,key,ARMS
from legal import legal_at

def budget(domain):
    root=W/domain
    smac=domain=='smac'
    stamp=read(root/'sealed.json')
    assert (root/'logs/final.exit').read_text().strip()=='0'
    with (root/'programs.csv').open(encoding='utf-8-sig')as f: rows=list(csv.DictReader(f))
    with (root/'summary.csv').open(encoding='utf-8-sig')as f: totals=list(csv.DictReader(f))
    seeds=SEEDS9[domain]
    paths=[]
    def count(subset):return [sum(int(v[k]) for v in subset)for k in ['steps','diagnostic']]
    for seed in seeds:
        for arm in ARMS:
            subset=[v for v in rows if int(v['seed'])==seed and v['k'] in {key(arm,i) for i in range(1,4)}]
            assert len(subset)==3
            paths.append(count(subset))
    assert all(v==([18432,8192] if smac else [165888,73728])for v in paths)
    train,probe=count(rows)
    assert (train,probe)==(len(seeds)*14*(6144 if smac else 55296),len(seeds)*8*(4096 if smac else 36864))
    base=warm=redo_train=redo_diag=0
    if smac:
        seen=set()
        for s in seeds:
            x=read(root/str(s)/'base.json')
            if x['ck'] not in seen:
                base+=sum(len(e['trace'])for e in x['dev'])
                seen.add(x['ck'])
        assert len(seen)==3
    else:
        warm=len(seeds)*32*18432
        base=len(seeds)*18432
        backup=root/'logs/pre_fix'
        for line in (backup/'existing.sha256').read_text().splitlines():
            h,file=line.split(maxsplit=1)
            assert h==sha(file)
        for file in sorted(backup.glob('*.npz')):
            p=root/file.stem
            with np.load(file)as old,np.load(p/'init1.npz')as new:
                assert old.files==new.files and all(np.array_equal(new[k],old[k])for k in new)
            with np.load(p/'init1_dev.npz')as q:
                # Recomputing argmax with the post-action mask fails at the first tick.
                assert (~np.take_along_axis(legal_at(q['states'][1]),q['actions'][0,...,None],2)).any()
            redo_train+=3*18432
            redo_diag+=1024
        assert redo_train==221184
    hg={tag:sum(int(v['n'])for v in totals if v['panel']==tag)for tag in ['id','ood']}
    hs={tag:sum(int(v['steps'])for v in totals if v['panel']==tag)for tag in ['id','ood']}
    assert sum(hg.values())==(17280 if smac else 368640)
    assert all(int(v['n'])==(len(seeds)* ( (80 if v['panel']=='id'else 40)if smac else 2048)) for v in totals)
    costs=read(root/'costs.json')
    assert costs['completed']==7*len(seeds)
    assert len([p for p in root.glob('3*/calls/*/try_*/request.json')])==costs['attempts']
    for item in read(root/'requests.json'):
        assert item['model_requested']=='gpt-6.3-astra' and item['effort']=='high'
    stats={}
    for k in ['init1','112','113','012','013','open2','open3','102','103']:
        a=[v for v in rows if v['k']==k]
        assert len(a)==len(seeds)
        stats[k]={col:sum(int(v[col])for v in a) for col in ['added','exposed','updated','revised','route','priority']}
        stats[k]['no_tactical_edit']=sum(not any(int(v[col])for col in ['revised','route','priority'])for v in a)
    out=dict(paths=len(paths),per_path=dict(train=paths[0][0],probe=paths[0][1]),
             shared_warm=warm,shared_base=base,dedup_train=train,dedup_probe=probe,
             rerun_train=redo_train,rerun_first_ticks_inferred=redo_diag,held_games=hg,held_steps=hs,
             total_with_reruns=warm+base+train+probe+redo_train+redo_diag+sum(hs.values()),llm=costs,programs=stats)
    paired=np.load(root/'paired.npz')
    result=read(root/'outcomes.json')
    info=read(root/'held_manifest.json')
    assert len(info)==15*len(seeds)
    for p,h in info.items():
        assert h==sha(root/p)
        x=read(root/p)
        assert sha(root/'sealed.json')==x['stamp']
        if not smac:assert sha((root/p).with_suffix('.npz'))==x['sha']
    for k,y in paired.items():
        tag,name=k.split('_')
        r=result[tag]['totals'][name]
        assert (y.sum(),y.size,y.sum(1).tolist())==(r['wins'],r['n'],r['by_seed'])
        for i,s in enumerate(seeds):
            p=root/'held'/str(s)/tag/(name+'.json')
            if smac:
                ep=read(p)['episodes']
                val=np.array([a['win'] for a in ep])
            else:
                with np.load(p.with_suffix('.npz'))as z:
                    val=(z['actions'][:,:,0]==9).any(0)
            assert np.array_equal(y[i],val)
    for tag in ('id','ood'):
        y={k:paired[tag+'_'+k].astype(int)for k in ARMS}
        for name,v in zip(['vs00','addD','addT','feedback','vsPPO','interaction'],[
          y['11']-y['00'],y['11']-y['10'],y['11']-y['01'],y['11']-y['open'],y['11']-y['ppo'],y['11']+y['00']-y['10']-y['01']]):
            r=result[tag]['primary'][name]
            assert abs(v.sum()*100/v.size-r['pp'])<1e-6
            if name!='interaction':assert (int((v==1).sum()),int((v==-1).sum()))==(r['saved'],r['lost'])
    save(root/'ledger.json',out)
    print(domain,train,probe,hg,hs,out['total_with_reruns'],costs)

if __name__=='__main__':
    for dom in sys.argv[1:] or ['smac','craft']:budget(dom)
