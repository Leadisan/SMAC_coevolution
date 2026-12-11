"""Compare released and trained observers against the same sealed post-game development labels."""
from pathlib import Path
import json,gzip,hashlib,sys,importlib.util
import numpy as np
from collections import defaultdict
HERE=Path(__file__).resolve().parent;H=HERE.parent;ROOT=H.parents[1]
sys.path.insert(0,str(H/'trials'))
import run
spec=importlib.util.spec_from_file_location('opp_screen_module',HERE/'duplex.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
def units(src):
    return {k:dict(position=u[1],alive=True,health=u[2],shield=u[3],radius={73:.5,74:.625,4:1.}[u[0]],unit_type_id=u[0]) for k,u in src.items()}
def main():
    stats=defaultdict(lambda:dict(target_n=0,correct=0,contact_n=0,contact_mae_sum=0.,ready_correct=0,active_not_nearest=0,nonnearest_correct=0))
    for p in sorted((HERE/'labels').glob('*.json.gz')):
        with gzip.open(p,'rt') as fd:ep=json.load(fd)
        if int(hashlib.sha256(str(ep['seed']).encode()).hexdigest()[:8],16)%5:continue
        with gzip.open(ROOT/ep['trace'],'rt') as fd:frames=list(map(json.loads,fd))
        configs={}
        params=json.loads((HERE/'trainonly_pursuit.json').read_text())['weights']
        for key in ('deployed','target_only','clock_only','both','half'):
            tracker=m.clock.Track() if key in ('deployed','clock_only') else m.tracker.LiveDecoder(params)
            estimator=m.clock.Estimator()
            if key in ('clock_only','both','half'):
                estimator=m.phase.Predictor(estimator,.5 if key=='half' else 1.)
                with np.load(HERE/'clock_train_only.npz') as z:estimator.weights=dict(z)
            configs[key]=(tracker,estimator)
        for r,l in zip(frames,ep['labels']):
            us=units(r['allies']);vs=units(r['visible_enemies']);s=dict(allies=us,visible_enemies=vs)
            for key,(tracker,estimator) in configs.items():
                tracker.update(s);cd=estimator.update(us,vs,tracker.follow)
                for e,(t,actual) in l.items():
                    q=stats[key]
                    if t in us and len(us)>1:
                        q['target_n']+=1;q['correct']+=int(tracker.follow[e]==t)
                        nearest=min(us,key=lambda a:m.tracker.d(us[a]['position'],vs[e]['position']))
                        if t!=nearest:q['active_not_nearest']+=1;q['nonnearest_correct']+=int(tracker.follow[e]==t)
                    if min(m.phase.eligible(r['visible_enemies'][e],a) for a in r['allies'].values())<=1.:
                        q['contact_n']+=1;q['contact_mae_sum']+=abs(cd[e]-actual);q['ready_correct']+=int((cd[e]<=8)==(actual<=8))
    for q in stats.values():
        q['target_accuracy']=q['correct']/q['target_n'];q['contact_mae']=q['contact_mae_sum']/q['contact_n'];q['ready_accuracy']=q['ready_correct']/q['contact_n']
    (HERE/'observer_diagnostics.json').write_text(json.dumps(stats,indent=1))
    print({k:[round(v[metric],4) for metric in ('target_accuracy','contact_mae','ready_accuracy')] for k,v in stats.items()})
if __name__=='__main__':main()
