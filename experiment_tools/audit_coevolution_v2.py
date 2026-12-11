"""Independent artifact checks; never infer completion from a live log."""
import argparse,hashlib,json
from pathlib import Path

def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def audit(root):
    protocol=read(root/'protocol.json');result=read(root/'result.json');errors=[];runs=[]
    assert result['status']=='complete'
    for f in sorted((root/'train').glob('*/*/result.json')):
        r=read(f);folder=f.parent;events=[json.loads(l) for l in (folder/'sampling/events.jsonl').read_text().splitlines()]
        steps=[e for e in events if e['event']=='env_step'];batches=sorted(folder.glob('batch_*/rollout.json'),key=lambda p:int(p.parent.name[6:]))
        if len(steps)!=protocol['env_steps_per_candidate_seed']:errors.append('budget '+str(folder))
        initial=root/'initial'/str(r['seed'])/'checkpoint.pt';prev=initial
        total=0;active=0;versions=[]
        for b in batches:
            roll=read(b);update=read(b.parent/'update/update.json');ck=b.parent/'update/checkpoint.pt'
            if roll['checkpoint_sha256']!=sha(prev) or update['input_checkpoint_sha256']!=sha(prev) or update['rollout_sha256']!=sha(b):errors.append('chain '+str(b))
            if update['actor_delta_l2']<=0 or update['old_logprob_error']>=1e-4 or update['old_value_error']>=1e-4:errors.append('learning '+str(b))
            total+=roll['env_steps'];active+=len(roll['transitions']);prev=ck
        if total!=r['env_steps'] or sha(Path(r['policy']))!=r['policy_sha256']:errors.append('result '+str(folder))
        runs.append({'seed':r['seed'],'goal':r['goal'],'arm':r['arm'],'steps':total,'active_steps':active,'checkpoint_sha256':sha(prev)})
    reference=read(root/'development/rule/episodes.json');ref=[(e['scenario_sha256'],e['initial_state_sha256']) for e in reference];evaluations=[]
    for folder in sorted((root/'development').iterdir()):
        ep=read(folder/'episodes.json');summary=read(folder/'summary.json')
        if len(ep)!=len(ref) or [(e['scenario_sha256'],e['initial_state_sha256']) for e in ep]!=ref:errors.append('pairing '+str(folder))
        if not all(e['complete'] and Path(e['replay']).is_file() for e in ep):errors.append('terminal/replay '+str(folder))
        wins=sum(e['outcome']=='win' for e in ep)
        if wins!=summary['wins']:errors.append('wins '+str(folder))
        evaluations.append({'label':folder.name,'wins':wins,'games':len(ep)})
    if len(runs)!=18 or len(evaluations)!=19:errors.append('missing arms')
    report={'status':'passed' if not errors else 'failed','errors':errors,'training_env_steps':sum(r['steps'] for r in runs),'option_training_steps':sum(r['active_steps'] for r in runs),'runs':runs,'development':evaluations,'unique_development_scenarios':len(ref),'development_games':sum(r['games'] for r in evaluations),'test_games':0,'method_comparison_complete':False,'llm_parameters_updated':False,'automatic_promotion':False}
    with (root/'independent_audit.json').open('x') as f:json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2));assert not errors
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('study',type=Path);a=p.parse_args();audit(a.study)
