"""Summarize harmful calls and missed openings in new development games only."""
import collections
import json
import sys
from pathlib import Path
from learn import CYCLE,FIELDS,load_rows,matches,save,split


def count(group):
    return [sum(row['delta']==d for row in group) for d in (1,-1,0)]


def main(n):
    here=CYCLE/'learning'/f'round_{n:03d}'
    previous=CYCLE/'learning'/f'round_{n-1:03d}'
    policy=json.loads((previous/'policy.json').read_text())['clauses']
    rows=[row for row in load_rows(here) if not split(row['seed'])]
    act=[row for row in rows if matches(row,policy)]
    rest=[row for row in rows if not matches(row,policy)]
    evidence={'clauses':policy,'new_development_single_deferral':{'triggered_delayBetter_immediateBetter_ties':count(act),'missed_delayBetter_immediateBetter_ties':count(rest)}}
    dev=CYCLE/'evaluation/rounds'/f'{n-1:03d}'/'development_report.json'
    if dev.is_file():
        report=json.loads(dev.read_text())
        evidence['dev_crosscheck']=report.get('wins',report.get('wins_by_arm',{}))
    why=(here/'supervisor.txt').read_text().strip()
    evidence['instruction']=why
    save(here/'previous.json',evidence)
    print(evidence)
if __name__=='__main__':main(int(sys.argv[1]))
