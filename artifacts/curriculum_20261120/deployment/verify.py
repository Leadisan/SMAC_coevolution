"""Compare the callable release with the frozen four-unit option on known behavior cases."""
import gzip
import json
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
STUDY=HERE.parent
sys.path.insert(0,str(STUDY/'rescue'))
from run import native,link,ROOT
native.HERE=HERE
native.__file__=__file__

def sampled():
    cases=native.read(STUDY/'group/scale_4.json')['cases']
    samples={}
    for i,r in enumerate(cases,1):
        if r['original']=='win' and r['candidate']!='win':k='lost_win'
        elif r['original']!='win' and r['candidate']=='win':k='gained_win'
        elif r.get('arm') is None:k='no_trigger'
        elif r.get('arm')=='base':k='tree_delegates'
        elif r.get('relay_steps',0):k='relay'
        else:continue
        samples.setdefault(k,i)
    assert len(samples)==5,samples
    return samples

def prepare():
    link(STUDY/'group/scale_manifest.json',native.manifest('scale'))
    base=native.read(ROOT/'artifacts/vision_advance_20261120/eval/arms/split_muster.json')
    pins=base['sources'].copy()
    for name in ['deployment/four_unit.py','group/available_skills.py','group/group_policy.py','group/guarded_relay.py','group/tree_4.json']:
        pins.update(native.frozen(STUDY/name))
    native.write(native.arm_path('four_unit'),dict(variant='four_unit',module=str((HERE/'four_unit.py').relative_to(ROOT)),sources=pins))
    for i in sampled().values():native.dispatch(('scale','four_unit',i))

def check():
    out={}
    for name,i in sampled().items():
        src=STUDY/f'group/games/scale/4/devhold_{i:03d}/tree/result.json'
        expected=native.read(src); home=native.home('scale','four_unit',i)
        att=home/str(native.read(home/'completion.json')['attempt']);got=native.read(att/'result.json')['episode']
        assert got['outcome']==expected['outcome'] and got['steps']==expected['steps'] and got['sc2_seed']==expected['seed']
        with gzip.open(att/'trace.jsonl.gz','rt') as f:trace=[json.loads(v) for v in f]
        for e in expected['trace']:
            row=trace[e['step']-1];assert row['actions']==e['orders'] and row['tactic']['original']==e['original']
        out[name]=dict(seed=got['sc2_seed'],trace_checked=len(expected['trace']),steps=got['steps'],outcome=got['outcome'])
    native.write(HERE/'release_verify.json',out)
if __name__=='__main__':
    op,*a=sys.argv[1:]
    if op=='one':native.one(a[0],a[1],int(a[2]),Path(a[3]))
    else:prepare();check()
