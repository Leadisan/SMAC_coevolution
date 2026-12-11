"""Measure whether the first learned detour improved actual two-beat displacement."""
from pathlib import Path
import gzip,json
from statistics import mean,median
from movement_estimate import DIRS
HERE=Path(__file__).resolve().parent
def frames(p):
    with gzip.open(p/'1/trace.jsonl.gz','rt') as f:return list(map(json.loads,f))
def result(p):return json.loads((p/'1/result.json').read_text())['episode']
def main():
    result_summary={}
    for arm in ['lane_verified','lane_forecast']:
        cases=[];n=w=oldwins=actors_lost=0
        for stage in ['train1','train2','train3']:
            root=HERE/'development/games'/stage/arm
            for marker in root.glob('*/complete.json'):
                new=marker.parent;ref=HERE.parent/'trials/games'/stage/'giant_cover_switch'/new.name
                nt,ot=frames(new),frames(ref);nr,old=result(new),result(ref)
                assert nr['initial_state_sha256']==old['initial_state_sha256'];n+=1;w+=nr['outcome']=='win';oldwins+=old['outcome']=='win'
                k=next((j for j,(f,b) in enumerate(zip(nt,ot)) if f['actions']!=b['actions']),None)
                if k is None:continue
                t=nt[k]['tactic'];a=t['actor'];i=int(a[1:]);d=ot[k]['actions'][i];vx,vy=DIRS[d]
                assert nt[k]['allies']==ot[k]['allies'] and nt[k]['masks']==ot[k]['masks']
                if k+2>=min(len(nt),len(ot)) or a not in nt[k+2]['allies'] or a not in ot[k+2]['allies']:
                    actors_lost+=1;continue
                q,p=nt[k+2]['allies'][a][1],ot[k+2]['allies'][a][1]
                delta=(q[0]-p[0])*vx+(q[1]-p[1])*vy
                cases.append(dict(stage=stage,index=int(new.name),decision=nt[k]['step'],actor=a,original=d,alternative=nt[k]['actions'][i],actual_delta=round(delta,3),predicted_delta=round(t['new_two_beat_progress']-t['old_two_beat_progress'],3),baseline=old['outcome'],candidate=nr['outcome']))
        samples=[r['actual_delta'] for r in cases]
        result_summary[arm]={'completed':n,'wins':w,'old_wins':oldwins,'first_branch_excluding_missing':len(cases),'actor_or_trace_missing':actors_lost,'true_progress_mean':round(mean(samples),3) if samples else None,'true_progress_median':round(median(samples),3) if samples else None,'better':sum(v>.05 for v in samples),'worse':sum(v<-.05 for v in samples),'unchanged':sum(abs(v)<=.05 for v in samples),'cases':cases}
    (HERE/'development/lane_effects.json').write_text(json.dumps(result_summary,indent=2))
    print({a:{k:v for k,v in r.items() if k!='cases'} for a,r in result_summary.items()})
if __name__=='__main__':main()
