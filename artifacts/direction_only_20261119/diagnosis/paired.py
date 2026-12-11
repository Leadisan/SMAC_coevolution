"""Attribute a correctable joint failure to physical coverage, reattack, or both."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path

STUDY = Path(__file__).resolve().parents[1]

def analyze(paths):
    count = Counter()
    supporting = defaultdict(set)
    examples = defaultdict(list)
    for path in paths:
        with gzip.open(path, 'rt') as f:
            scene = json.load(f)
        seed = scene['seed']
        count['scenes'] += 1
        for w in scene['opportunities']:
            branches = w['branches']; rule = w['strong']; baseline = branches[str(rule)]
            count['opportunities'] += 1
            count['strong_joint'] += baseline['joint']
            count['any_joint'] += any(v['joint'] for v in branches.values())
            tags = defaultdict(list)
            for a, b in branches.items():
                if int(a) == rule:
                    continue
                if not baseline['joint'] and b['joint']:
                    key = 'fix_coverage' if baseline['returned'] else ('fix_contact' if baseline['actual'] else 'fix_both')
                elif baseline['joint'] and not b['joint']:
                    key = 'lose_coverage' if b['returned'] else ('lose_contact' if b['actual'] else 'lose_both')
                else:
                    continue
                tags[key].append((int(a),b))
                if key.startswith('fix_') and b['alive4'] and b['loss4'] <= baseline['loss4']:
                    tags['fix_at_equal_or_better_safety'].append((int(a),b))
                if key.startswith('fix_') and b['alive4'] and not baseline['alive4']:
                    tags['fix_and_avoid_death'].append((int(a),b))
            for tag, choices in tags.items():
                count[tag] += 1; supporting[tag].add(seed)
                if len(examples[tag]) >= 4 or any(x['seed']==seed for x in examples[tag]):continue
                a,b = choices[0]
                fields=('actual','known','observed_coverage','returned','alive4','hp4','outcome')
                examples[tag].append(dict(seed=seed,step=w['step'],roles=[w['owner'],w['target']],base=rule,alternative=a,
                    before=baseline['standing_coverage'],ends={str(rule):{k:baseline[k] for k in fields},str(a):{k:b[k] for k in fields}}))
    return dict(counts=count,scenes_by_kind={k:len(s) for k,s in supporting.items()},examples=examples, definition='First multi-route choice in each invocation under the strong reference. A case may have both a gain and distinct loss modes across different alternatives. Unknown coverage never earns J.')

if __name__=='__main__':
    args=argparse.ArgumentParser();args.add_argument('output',type=Path);args.add_argument('--max-original-seed',type=int,default=86110143);a=args.parse_args()
    paths=[p for p in sorted((STUDY/'data/shards').glob('*.gz')) if 86110000<=int(p.name.split('.')[0])<=a.max_original_seed]
    result=analyze(paths)
    with a.output.open('x') as out:json.dump(result,out,indent=2,ensure_ascii=False);out.write('\n')
    print(result['counts'],result['scenes_by_kind'])
