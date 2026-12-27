"""Read-only consistency and restore checks, including supplemental interventions."""
from post4 import *
import re
def run():
    stamp=sha(W/'sealed.json')
    rows=[]
    for s in SEEDS:
        file=W/'additional'/str(s)
        q=load(file/'individual.json')
        assert stamp==q['seal']
        rows.extend(q['skills'])
        for info in load(file/'result.json')['skills']:
            item=next(r for r in q['skills'] if r['name']==info['name'])
            for prefix,key in [('', 'updated_disabled'),('old_gate_','old_disabled')]:
                f,a=check_record(file/(prefix+info['file']),2048,equip(np.load(W/'test.npy'),profile(s)))
                assert int(f[-1,:,22].sum())==item[key]
        f,_=check_record(file/'neither.npz',2048)
        assert int(f[-1,:,22].sum())==load(file/'result.json')['summary']['neither']
    write('individual.csv',rows)
    assert len(rows)==38
    assert len([r for r in rows if r['old_contribution']*r['updated_contribution']<0])==3
    scores=load(W/'scores.json')
    for panel in ('id','ood'):
        y=scores[panel]
        for k,v in y['contrasts'].items():
            if k in ARMS:
                assert v['saved']-v['lost']==v['net']==y['wins']['full4']-y['wins'][k+'4']
        for name in ARMS:
            assert np.isclose(y['rate'][name+'4'],100*y['wins'][name+'4']/y['n'])
    count=0
    for p in W.glob('*.md'):
        for target in re.findall(r'\]\(([^)]+)\)',p.read_text()):
            assert (p.parent/target).exists(),(p,target)
            count+=1
    for g in range(4):
        for label in ['main','held','additional','isolated']:
            assert (W/'logs'/f'{label}.{g}.log').read_text().splitlines()[-1].startswith('complete ')
    for label in ['analysis','primary','before']:
        for row in (W/(label+'.sha256')).read_text().splitlines():
            h,p=row.split(maxsplit=1)
            assert sha(p)==h
    assert not (W/'failed').exists()
    print('OK',count,'links',len(rows),'individual skill contrasts',sum(a['unique_rollouts']for a in scores.values()),'primary and prespecified auxiliary trajectories')
if __name__=='__main__':run()
