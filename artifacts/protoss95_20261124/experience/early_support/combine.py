"""Measure development coverage while preserving original, counterfactual and learned scores separately."""
from pathlib import Path
from collections import Counter
import json,gzip,statistics
HERE=Path(__file__).resolve().parent;E=HERE.parent
def read(p):return json.loads(p.read_text())
def main():
    old=read(E/'development_pairs.json');late={x['seed']:x for x in read(E/'conditional/matrix.json')};early=read(HERE/'matrix.json')
    tags={e['seed']:e for e in read(HERE/'pressure_targets.json')['events']};records=[]
    group=Counter();meaning={}
    for r in early:
        seed=r['seed'];baseline=r['outcome'];earlier=old[str(seed)];old_win=[a['arm'] for a in earlier['alternatives'] if a['outcome']=='win']
        late_win=[a for a,s in late.get(seed,{}).get('outcomes',{}).items() if s=='win' and a!='control']
        early_win=[a for a,s in r['outcomes'].items() if s=='win' and a!='control']
        if baseline=='loss':
            group['original_losses']+=1;group['archive_resolved']+=bool(old_win);group['archive_or_late']+=bool(old_win or late_win)
            group['any_of_three']+=bool(old_win or late_win or early_win);group['early_alone_any']+=bool(early_win)
            rec=dict(seed=seed,any_prior=bool(old_win or late_win),originally_without_late_window=seed not in late,
                     early_win_arms=early_win,prior_win_arms=old_win+late_win,anchor=r['anchor'],paths={a:d['path'] for a,d in r['trials'].items()})
            records.append(rec)
        if seed in tags:
            flag='actually_bound' if tags[seed]['at_entry'] else 'other_target_or_idle'
            for a in r['trials']:
                if a not in r['outcomes'] or a=='control':continue
                bucket=meaning.setdefault(a,{}).setdefault(flag,Counter())
                bucket['physical']+=1;bucket['rescues']+=int(baseline!='win' and r['outcomes'][a]=='win');bucket['costs']+=int(baseline=='win' and r['outcomes'][a]!='win')
    out=dict(coverage=dict(group),meaning=meaning,losses=records)
    (HERE/'combined_development.json').write_text(json.dumps(out,indent=1,ensure_ascii=False))
    print(dict(group));print(meaning)
if __name__=='__main__':main()
