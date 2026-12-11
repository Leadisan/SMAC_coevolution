"""Check whether the geometric threat really acquired and fired at the bound ally."""
from pathlib import Path
from collections import Counter
import json,gzip
HERE=Path(__file__).resolve().parent;H=HERE.parents[1];ROOT=H.parents[1]
def main():
    train=json.loads((HERE/'train_spec.json').read_text())
    events=[]
    for r in train:
        label=H/'opponent/labels'/f"{r['seed']}.json.gz"
        if not label.exists():continue
        with gzip.open(label,'rt') as fd:d=json.load(fd)
        p=ROOT/r['path'];raw=json.loads(p.read_text());assert raw['trace_sha']==d['sha']
        b=r['anchor'];j=b['step']-1;s=b['subject'];e=b['target'];frames=d['labels'];end=min(len(frames)-1,j+4)
        assigned=next((i-j for i in range(j,end+1) if frames[i].get(e,[None])[0]==s),None)
        release=next((i-j for i in range(j+1,end+1) if e in frames[i] and e in frames[i-1] and
                      frames[i-1][e][0]==s==frames[i][e][0] and frames[i][e][1]>max(0,frames[i-1][e][1]-8)+.4),None)
        events.append(dict(seed=r['seed'],step=j+1,actor=s,enemy=e,at_entry=frames[j].get(e,[None])[0]==s,
                           alternative=frames[j].get(e,[None])[0],assigned_by_four=assigned,observed_stable_release=release,
                           original_outcome=r['outcome']))
    stats={}
    for grp in ['all','win','loss','draw']:
        g=[e for e in events if grp=='all' or e['original_outcome']==grp];stats[grp]=dict(n=len(g),at_entry=sum(e['at_entry'] for e in g),acquired=sum(e['assigned_by_four'] is not None for e in g),fired_for_bound=sum(e['observed_stable_release'] is not None for e in g),opening=sum(e['step']<=2 for e in g))
    (HERE/'pressure_targets.json').write_text(json.dumps(dict(groups=stats,events=events),indent=1));print(stats)
if __name__=='__main__':main()
