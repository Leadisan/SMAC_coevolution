"""Train and freeze a selector from prespecified development IDs, with grouped scenario bootstrap seeds."""
import argparse,json
from collections import Counter
from pathlib import Path
from switch_fit import sample,train,eval_on,choose,ARMS,SEEDS
from summary import P,gettrace,features
from run import arm_lock,sha
MEDICAL=['crossfire','medical_risk','lure','lure_one','fire_once','role_trial','glm_now','glm_later','fire_profit','fire_trade']
def fit(name,limit,arms):
    sets=sample('R1');eligible={i for i in range(1,limit+1) if features(gettrace('R1','champ',i)[0])['med']}
    records={a:[r for r in sets[a] if r['scene'] in eligible] for a in arms}
    models=train(records);data=dict(training_seeds=SEEDS,training_stage='R1',upper_scene_id=limit,arms=arms,medical_only=arms,trees=models,
         include=['switch_deploy.py','switch_features.py',*[a+'.py' for a in arms]])
    for d in ['endgame','pair_trial','relay','lure','fire_trial','glm_now','fire_profit']:
        if (P/(d+'.py')).exists() and d+'.py' not in data['include']:data['include'].append(d+'.py')
    dest=P/(name+'.json');assert not dest.exists()
    dest.write_text(json.dumps(data,indent=2))
    controller='from switch_deploy import Controller\nclass TeamPolicy(Controller):\n    def __init__(self):\n        super().__init__('+repr(name)+')\n'
    (P/(name+'.py')).write_text(controller);arm_lock(name)
    (P/(name+'_training.json')).write_text(json.dumps(dict(ensemble=eval_on(records,models),individual={s:eval_on(records,{s:m}) for s,m in models.items()},arm_stats={a:dict(changed=sum(r['change'] for r in rs),wins=sum(r.get('winning',0)==1 for r in rs),lost=sum(r.get('winning',0)==-1 for r in rs)) for a,rs in records.items()},records=records),indent=2))
    print(name,eval_on(records,models))
if __name__=='__main__':
    import sys
    fit(sys.argv[1],int(sys.argv[2]),sys.argv[3].split(','))
