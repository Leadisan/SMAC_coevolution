"""Separate, tool-free shadow proposals with exactly the archived V13 evidence."""
from pathlib import Path

from paper_coev.coev_v13.common import DIR,read,digest,sha,exact,MODEL
from paper_coev.coev_v13 import upper,contracts,viability

HERE=Path(__file__).resolve().parent
SEEDS=(6300,6400,6700)


def data(tag,panel):
    assert '_dev_' in tag
    folder=DIR/'jobs'/tag
    j=read(folder/'job.json')
    assert j['kind']=='dev' and j['panel']==panel and j['tag']==tag
    assert read(folder/'ok.json')==dict(job=digest(j),sha=sha(folder/'result.json'),code=0)
    r=read(folder/'result.json')
    assert r['job_sha']==digest(j)
    return j,r


def propose(s):
    base=DIR/'seeds'/f's{s}'/'decisions'
    item=read(base/'D_plan2.json')
    j,r=data(item['finaltag'],'explore_192')
    assert j['plan']==item['history']['plan'] and '2' in j['lib']
    root=DIR/'calls'/f'demand_s{s}_adaptive_3'
    orig=read(root/'accepted.json')
    prompt=(root/orig['attempt']/'prompt.txt').read_text()
    schema=upper.obj(a=upper.task_schema(),b=upper.task_schema())
    assert digest([MODEL,'high',prompt,schema])==orig['input']
    assert orig['answer']==read(base/'updated.json')['menu']
    prompt+='\n'+(HERE/'guide.txt').read_text()

    def validate(ans):
        assert contracts.executable(ans['a'])!=contracts.executable(ans['b'])
        for k in 'ab':
            task=ans[k]
            contracts.validate_task(task)
            plan=contracts.overlay(j['plan'],'3',task)
            v=viability.validate_new(r,plan,{**j['lib'],'3':dict(task=task)},'3')
            assert v['exact_inputs']

    label=f's{s}'
    upper.infer(label,prompt,schema,validate,run=HERE/'calls')


if __name__=='__main__':
    exact(HERE/'design.json',{name:sha(HERE/name) for name in ('guide.txt','protocol.md','query.py')})
    for seed in SEEDS:
        propose(seed)
