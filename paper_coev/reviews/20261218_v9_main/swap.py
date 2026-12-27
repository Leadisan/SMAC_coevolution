"""V9 post-hoc diagnostic. Cross the current adapter/embedding with all other weights."""
import sys
from pathlib import Path
import torch
from probe_before_joint import ROOT as PRE,JOBS,EXP,key,read,save_json,assert_paired,DiagnosticRunner,run_eval,sha,compare
from recheck_before_joint import verify

ROOT=PRE.parent/'swap'
GRID=[(s,i,bg) for s in [2100,2200,2300] for i in (1,2,3) for bg in (0,1)]
def cross(name,bg,j,sid):
    target=ROOT/(name+'_background_'+str(bg))
    target.mkdir(parents=True,exist_ok=True)
    source=[]
    for phase in ('explore','joint'):
        x=read(JOBS/(name+'_'+phase)/'result.json')
        assert sha(x['ckpt'])==x['final_sha']
        source.append(x['ckpt'])
    assert source[1]==j['ckpt']
    slot=j['slots'][sid]
    f=target/'cross.pt'
    if not f.exists():
        orig=torch.load(source[bg],map_location='cpu',weights_only=False)
        specific=torch.load(source[1-bg],map_location='cpu',weights_only=False)['state_dict']
        weights=orig['state_dict']
        for k in weights:
            if k=='z_embed.weight':weights[k][slot].copy_(specific[k][slot])
            elif k.startswith('skill_adapters.'+str(slot)+'.'):weights[k].copy_(specific[k])
        orig['metadata']=dict(diagnostic='old V9 dev only',background=source[bg],specialist=source[1-bg],slot=slot)
        torch.save(orig,f)
    before=torch.load(source[bg],map_location='cpu',weights_only=False)['state_dict']
    other=torch.load(source[1-bg],map_location='cpu',weights_only=False)['state_dict']
    now=torch.load(f,map_location='cpu',weights_only=False)['state_dict']
    assert set(now)==set(before)==set(other)
    diffs=[]
    for k,v in now.items():
        expected=before[k].clone()
        if k=='z_embed.weight':expected[slot]=other[k][slot]
        if k.startswith('skill_adapters.'+str(slot)+'.'):expected=other[k]
        assert torch.equal(expected,v)
        if not torch.equal(v,before[k]):diffs.append(k)
    assert len(diffs)>1
    save_json(target/'receipt.json',dict(spec=sha(source[1-bg]),background=sha(source[bg]),output=sha(f),slot=slot,changes=diffs))
    return target,f
def run(gpu):
    torch.set_num_threads(1)
    torch.cuda.set_device(gpu)
    for s,i,bg in GRID[gpu::4]:
        name=key(s,i)
        tag=name+f'_probe_new_{i}'
        j=read(JOBS/tag/'input.json')
        assert j['panel']==EXP and j['kind']=='dev'
        target,f=cross(name,bg,j,f'new_{i}')
        r=run_eval(target,'cross',EXP,j['program'],j['slots'],f,torch.device('cuda:'+str(gpu)),
                    16,64+16*gpu,runner_cls=DiagnosticRunner,runner_kwargs=j['kwargs'])
        assert_paired(r,read(JOBS/tag/'result.json'))
        print(tag,bg,flush=True)
def check():
    rows=[]
    for s,i,bg in GRID[::2]:
        name=key(s,i)
        tag=name+f'_probe_new_{i}'
        j=read(JOBS/tag/'input.json')
        sid=f'new_{i}'
        a=read(PRE/tag/'pre.json')
        d=read(JOBS/tag/'result.json')
        b,c=[read(ROOT/(name+'_background_'+str(n))/'cross.json') for n in (0,1)]
        nsteps=0
        for n,q,ref in [(0,b,a),(1,c,d)]:
            target,f=cross(name,n,j,sid)
            assert_paired(ref,q)
            assert sha(f)==q['ckpt_sha'] and q['program_sha']==ref['program_sha']
            nsteps+=verify(150,q)
            for x,y in zip(ref['episodes'],q['episodes']):
                t,u=(v['planner_telemetry'] for v in (x,y))
                assert bool(t['skill_step_counts'].get(sid))==bool(u['skill_step_counts'].get(sid))
                if not t['skill_step_counts'].get(sid):
                    assert t['actions_sha256']==u['actions_sha256'] and x['won']==y['won']
        row=dict(name=name,steps=nsteps,wins=[v['wins'] for v in (a,b,c,d)],
            spec_on_early=compare(b,a),spec_on_late=compare(d,c),context_on_early=compare(c,a),
            context_on_late=compare(d,b),both=compare(d,a))
        row['interaction']=row['spec_on_late']['net']-row['spec_on_early']['net']
        assert row['interaction']==row['context_on_late']['net']-row['context_on_early']['net']
        print(name,row['wins'],[row[k]['net'] for k in ('spec_on_early','spec_on_late','context_on_early','context_on_late','both')],row['interaction'])
        rows.append(row)
    total={k:{a:sum(r[k][a] for r in rows) for a in ['saved','lost','net']} for k in ['spec_on_early','spec_on_late','context_on_early','context_on_late','both']}
    total.update(nsteps=sum(r['steps'] for r in rows),wins=[sum(x) for x in zip(*(r['wins'] for r in rows))],interaction=sum(r['interaction'] for r in rows))
    print(total)
    save_json(ROOT/'results.json',dict(rows=rows,total=total))
if __name__=='__main__':
    if len(sys.argv)>1:run(int(sys.argv[1]))
    else:check()
