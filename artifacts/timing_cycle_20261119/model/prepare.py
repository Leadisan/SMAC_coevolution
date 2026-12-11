"""Select paired development examples without looking at confirmation scenes."""
import argparse
import collections
import json
import sys
from pathlib import Path
CYCLE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(CYCLE/'learning'))
from learn import FIELDS,load_rows,matches,split


def example(r):
    def outcome(x):
        return [x['actor_action'],x['win'],round(x['hp4'],2),x['attack_reset_steps']]
    rc=r['delay']['recheck'] or {}
    return [r['id'],r['owner'],r['target'],[round(r['features'][k],2) if r['features'][k] is not None else None for k in FIELDS],
            outcome(r['immediate']),outcome(r['delay']),rc.get('same_pair_started',rc.get('status')),r['first_different_joint_step']]


def brief(rows):
    return [sum(r['delta']==d for r in rows) for d in (1,-1,0)]


def main(n):
    folder=CYCLE/'learning'/f'round_{n:03d}'
    rows=[r for r in load_rows(folder) if not split(r['seed'])]
    model=CYCLE/'model'/f'r{n:03d}'
    model.mkdir(exist_ok=True)
    prev=json.loads((folder/'previous.json').read_text()) if (folder/'previous.json').exists() else {}
    clauses=prev.get('clauses',[])
    def key(r):
        # In later rounds put harmful triggers and missed opportunities near the top.
        bad=bool(clauses and ((r['delta']==-1 and matches(r,clauses)) or (r['delta']==1 and not matches(r,clauses))))
        return (-bad,r['same_action'],r['seed'],r['step'])
    examples=[]
    for d in [1,-1,0]:
        candidates=sorted((r for r in rows if r['delta']==d),key=key)
        selected=set()
        for r in candidates:
            if r['seed'] in selected:continue
            selected.add(r['seed']);examples.append(example(r))
            if len(selected)==2:break
    tied=next((r for r in rows if r['first_different_joint_step'] is None),None)
    if tied and tied['id'] not in {r[0] for r in examples}:examples.append(example(tied))
    summaries={}
    for field in FIELDS:
        vals=sorted(r['features'][field] for r in rows if r['features'][field] is not None)
        if not vals or vals[0]==vals[-1]:continue
        mid=vals[len(vals)//2]
        if mid==vals[-1]:mid=vals[(len(vals)-1)//4]
        if mid==vals[-1]:mid=vals[0]
        summaries[field]=[round(mid,2),brief([r for r in rows if r['features'][field] is not None and r['features'][field]<=mid]),brief([r for r in rows if r['features'][field] is not None and r['features'][field]>mid])]
    prompt=('SC2 game research. You supervise a frozen Stalker direction skill. Current classifier is only for originally eligible calls. Choose ONE falsifiable rule to DEFER for exactly one decision, execute the original entire team controller that frame, then recheck. Otherwise start now. Both arms share original unit, target, direction model and future rules. Optimize paired whole-game wins, not movement metrics. Reason from observed development paired native replays; no final tests. Discuss contradictions without misreading outcomes.\n'
      +'Feature tuple '+','.join(FIELDS)+'. cd=weapon loops; ready_in_steps=ceil(cd/8); hp_ratio includes shields; range_slack=attack radius minus target distance. standing_cover=current enemy weapon circles; n_lower_routes=legal lower-cover routes; best_cover_gain=greatest projected reduction. allies counts=either able to attack bound enemy or also ready (cd<=8). Counts do not mean damage.\n'
      +'Cases=[seed:step,unitIndex,targetIndex,feature tuple,immediate[action,win,hp4,originalTargetCooldownResetSteps],delay[same fields],recheck same pair or null,first divergence]. Codes stop=1, cardinal=2..5, attack=6+targetIndex. Win 1 or 0. Four-decision hp is an outcome, forbidden as input.\n'+json.dumps(examples,separators=(',',':'))+'\n'
      +'Per-feature training split descriptive counts [cut,[delay better,immediate better,tie] at/below,[same counts] above]. Anchors share scenes. '+json.dumps(summaries,separators=(',',':'))+'\n')
    if prev:prompt+='Supervisor reflection using DEVELOPMENT games only: '+json.dumps(prev,ensure_ascii=False,separators=(',',':'))+'\n'
    prompt+='Return only JSON {"clauses":[{"feature":"one listed feature","op":"le or ge","threshold":number}],"mechanism":"short prediction distinguishing matched cases, with a counterexample if present","evidence":["exact listed seed:step","exact second seed:step"],"falsifier":"short future observation"}. Allow maximum two conjuncts. Give a testable alternative even if uncertain; local fitting may adjust cutoffs only. No new skill or directional updates.'
    dest=model/'prompt.txt'
    if dest.exists() and dest.read_text()!=prompt:raise RuntimeError('Prompt already frozen')
    dest.write_text(prompt)
    print('training rows',len(rows),'cases',len(examples),'chars',len(prompt),'classes',brief(rows))

if __name__=='__main__':main(int(sys.argv[1]))
