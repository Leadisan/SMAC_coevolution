"""Audit completed development games and collect paired switches, including original wins lost."""
import gzip, json
from collections import Counter
from pathlib import Path
HERE=Path(__file__).resolve().parent
ARCH=HERE.parents[2]/'artifacts/cycle_20261122/protoss/games';TRIALS=HERE.parent/'trials/games'
DIR=HERE/'development/games'
def record(path):return json.loads((path/'1/result.json').read_text())['episode']
def frames(path):
    with gzip.open(path/'1/trace.jsonl.gz','rt') as f:return list(map(json.loads,f))
def clip(f):
    return dict(step=f['step'],actions=f['actions'],allies=f['allies'],visible_enemies=f['visible_enemies'])
def main():
    results={};flips=[]
    for split in ['learn','dev','train1','train2','train3']:
        root=(TRIALS if split.startswith('train') else ARCH)/split/'giant_cover_switch'
        for arm in sorted((DIR/split).glob('*')):
            counts=Counter()
            for marker in arm.glob('*/complete.json'):
                new=marker.parent;old=root/new.name
                nr,orr=record(new),record(old)
                assert all(nr[k]==orr[k] for k in ('sc2_seed','initial_state_sha256','scenario_sha256'))
                w0,w1=orr['outcome']=='win',nr['outcome']=='win'
                counts['n']+=1;counts['old_win']+=int(w0);counts['new_win']+=int(w1)
                counts['saved']+=w1 and not w0;counts['lost']+=w0 and not w1;counts['draw']+=nr['outcome']=='draw'
                if w0==w1:continue
                ft,bt=frames(new),frames(old)
                ix=next(j for j,(n,b) in enumerate(zip(ft,bt)) if n['actions']!=b['actions'])
                assert ft[ix]['allies']==bt[ix]['allies'] and ft[ix]['masks']==bt[ix]['masks'] and ft[ix]['visible_enemies']==bt[ix]['visible_enemies']
                flips.append(dict(split=split,arm=arm.name,index=int(new.name),seed=nr['sc2_seed'],initial=nr['initial_state_sha256'],old=orr['outcome'],new=nr['outcome'],first_branch=clip(ft[ix]),old_command=bt[ix]['actions'],new_option=ft[ix]['tactic'],after_four_new=clip(ft[min(ix+4,len(ft)-1)]),after_four_old=clip(bt[min(ix+4,len(bt)-1)])))
            results[split,arm.name]=dict(counts)
    joined={}
    for a in sorted({a for _,a in results}):
        rows=[results[s,a] for s in ['train1','train2','train3'] if (s,a) in results]
        if rows:joined[a]=dict(sum((Counter(row) for row in rows),Counter()))
    total={'splits':{f'{s}/{a}':r for (s,a),r in results.items()},'new_development_72':joined}
    (HERE/'development/paired_counts.json').write_text(json.dumps(total,ensure_ascii=False,indent=2))
    (HERE/'development/changed_outcomes.json').write_text(json.dumps(flips,ensure_ascii=False,indent=2))
    print([x for x in joined.items() if x[1]['n']==72])
if __name__=='__main__':main()
