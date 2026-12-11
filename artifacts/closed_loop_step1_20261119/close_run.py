"""Verify task-level chain, including which evidence could have reached GLM before the fresh test."""
from pathlib import Path
import json
from model.review import read,sha,write

ROOT=Path(__file__).resolve().parent
def main():
    model=ROOT/'model'
    train=ROOT/'learning'
    ev=ROOT/'evaluation'
    train_audit=read(train/'training_audit.json')
    assert train_audit['status']=='complete' and train_audit['environment_steps']==24576
    contract=read(model/'contract.json')
    proto=read(train/'protocol.json')
    assert proto['weights']['revised']==contract['route_weight']
    heads={}
    for arm in ('control','revised'):
        for seed in (171,172,173):
            p=train/arm/f'seed-{seed}'
            summary=read(p/'summary.json')
            assert summary['status']=='complete' and summary['environment_steps']==4096
            assert sha(p/'policy.json')==read(ev/f'checkpoints_{arm}.json')[str(seed)]==summary['final_head_sha256']
            heads[f'{arm}_{seed}']={'checkpoint':str((p/'policy.json').relative_to(ROOT)),'sha256':summary['final_head_sha256'],
                                    'training_steps':summary['environment_steps'],'seed':seed}
    decisions=read(model/'deploy/frozen.json')
    ledgers={}
    for phase in ('improve','old_card','new_card'):
        work=model/phase
        recorded=read(work/'live.receipt')
        client=read(work/'client.json')
        assert recorded['request_count']==1 and recorded['model']=='glm-5.3'
        assert not client['is_error'] and client['num_turns']==1
        assert read(work/'offline.check')['prompt_sha256']==sha(work/'prompt.txt')
        ledgers[phase]={k:client['usage'][k] for k in ('input_tokens','output_tokens','cache_read_input_tokens','cache_creation_input_tokens')}
    old_lines=(model/'old_card/prompt.txt').read_text().splitlines()
    new_lines=(model/'new_card/prompt.txt').read_text().splitlines()
    assert len(old_lines)==len(new_lines)==6
    for old_text,new_text in zip(old_lines,new_lines):
        if old_text.startswith(('能力描述：','健康启动时的一个按时间选取的记录：')):
            assert old_text.split('：',1)[0]==new_text.split('：',1)[0]
        else:assert old_text==new_text
    for phase in ('old_card','new_card'):
        receipt=read(model/phase/'live.receipt')
        assert receipt['max_tokens']==2300 and receipt['effort']=='low'
    keys=('input_tokens','output_tokens','cache_read_input_tokens','cache_creation_input_tokens')
    totals={k:sum(v[k] for v in ledgers.values()) for k in keys}
    freeze=(model/'deploy/frozen.json').stat().st_mtime_ns
    attempts=list((ev/'games/fresh').glob('*/*/attempt-*/process.log'))
    dev_finishes=list((ev/'games/development').glob('*/*/completed.json'))
    assert len(dev_finishes)==136 and max(x.stat().st_mtime_ns for x in dev_finishes)<=freeze
    assert len(attempts)>=408 and min(x.stat().st_mtime_ns for x in attempts)>=freeze
    assert len(list((ev/'games/fresh').glob('*/*/completed.json')))==408
    for s,n in [('development',136),('fresh',408)]:
        assert read(ev/f'{s}_cards.json')['games']==read(ev/f'{s}_audit.json')['native_games']==n
        assert (ROOT/f'{s}_assessment.json').is_file()
    related=('PROTOCOL.md','evidence/baseline_card.json','evidence/paired_probes.json','model/contract.json',
             'learning/protocol.json','learning/training_audit.json','model/old_card/capability.json','model/new_card/capability.json',
             'model/deploy/frozen.json','evaluation/development_audit.json','evaluation/fresh_audit.json','fresh_assessment.json')
    write(ROOT/'closure.json',dict(status='complete',real_training_steps=24576,scored_native_games=544,independent_confirmation_scenes=24,
         checked_sources={p:sha(ROOT/p) for p in related},checkpoints=heads,glm_calls=ledgers,glm_usage_total=totals,
         plan_from_old_card=decisions['old_plan'],plan_from_new_card=decisions['new_plan'],
         receipt_precedes_fresh=True,actual_external_model_param_updates=0))
    print(totals)
if __name__=='__main__':main()
