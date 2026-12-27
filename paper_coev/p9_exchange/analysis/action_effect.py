"""Frozen replay analysis on the same old PPO1 histories for all four P9 arms.
No SC2 launch. No test trajectories. Greedy changes are not counterfactual wins.
"""
import sys, os, csv, json
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']=''
PAPER=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(PAPER/'p9/smac'),str(PAPER/'p9'),str(PAPER.parent)]
from play import new,actor,signals,dim,blank,read,torch,F,np,SEEDS,sha
DST=PAPER/'runs/p9_exchange/smac'
P9=PAPER/'runs/bicoskill_p9/smac'
B=8
def prefix(path):
    with np.load(path/'states.npz') as arr:
        t=arr['t']
        valid=0
        while valid+B<=len(t) and np.all(t[valid:valid+B]==valid//B):valid+=B
        assert valid>0
        x=[arr[k][:valid]for k in ['o','av','prev','t','lead']]
    assert (x[2][:B]==-1).all() and (x[2][B:]>=0).all()
    assert np.all(x[4].reshape(-1,B,5)==x[4][:B])
    return x
def flat(x):
    x=torch.as_tensor(x,dtype=torch.float32)
    return x.reshape(-1,B*5,*x.shape[2:])
@torch.no_grad()
def score(s,a,ins):
    o,av,prev,t,lead=ins
    old=P9/str(s)
    init=read(old/'init1.json')['bank']
    src,k=(old,{'FF':'112','OO':'open2'}.get(a)) if a in ['FF','OO'] else (DST/str(s),a)
    r=read(src/f'{k}.json')
    f=src/f'{k}.pt'
    assert sha(f)==r['ck'] and r['bank'][:len(init)]==init
    lib,tac=r['bank'],r['tactics']
    net,_=new(s,'base',[],dev='cpu')
    data=torch.load(f,map_location='cpu',weights_only=False)
    net.load_state_dict(data['net'])
    net.eval()
    w=data['w']
    basis,_,ev,geo=signals(lib,*ins,tac)
    default=signals(lib,*ins,blank())[0]
    q=dim(init)
    assert np.array_equal(basis[...,q:-1],default[...,q:-1])
    prev_t=flat(prev).long()
    last=F.one_hot(prev_t.clamp(min=0),11).float()*(prev_t>=0)[...,None]
    x=net.build_actor_input(flat(o),last,None)
    h=torch.zeros((1,B*5,net.hidden_dim))
    args=(net,w,x,flat(basis),flat(av),h)
    logits,_,terms=actor(*args,geo=flat(geo),return_skill_logits=True)
    other=actor(net,w,x,flat(default),flat(av),h,geo=flat(geo))[0]
    orig=logits.argmax(-1)
    drop_d=logits-terms[...,q:].sum(-1)
    priority=flat(basis)[...,-1]
    d_effect=drop_d.argmax(-1)!=orig
    d_chg=(other-terms[...,q:].sum(-1)).argmax(-1)!=other.argmax(-1)
    valid=flat(av).sum(-1)>1
    def count(t):return int((t & valid).sum().item())
    target=(flat(av)[...,6:].sum(-1)>=2)
    active=np.zeros_like(lead,dtype=bool)
    for z in ev[len(init):]:active |= z[...,1].astype(bool)
    scope=flat(active).bool()
    assert ((orig>=0)&(orig<11)).all() and not count(d_effect&~scope)
    attack_shift=(orig>=6)&(drop_d.argmax(-1)>=6)&d_effect
    return dict(seed=s,arm=a,ticks=len(t)//B,decisions=count(valid),covered_D=count(scope),
                D=count(d_effect),D_without_T=count(d_chg),T=count(orig!=other.argmax(-1)),
                priority=count((logits-priority).argmax(-1)!=orig),
                old_gate_route=count((other+priority).argmax(-1)!=orig),
                d_changes_with_t_only=count(d_effect&~d_chg),d_changes_without_t_only=count(d_chg&~d_effect),
                lead_D=count(d_effect & flat(lead).bool()),late_D=count(d_effect&(torch.arange(orig.shape[0])[:,None]>=20)),
                target_choice=count(target),target_covered=count(scope&target),retarget=count(attack_shift),
                enter_exit_attack=count((orig>=6)!=(drop_d.argmax(-1)>=6)),
                move_stop=count((orig<6)&(drop_d.argmax(-1)<6)&d_effect))
def main():
    arms=['FF','OO'] if '--original' in sys.argv else ['FF','FO','OF','OO']
    rows=[]
    for s in SEEDS:
        z=prefix(P9/str(s))
        for a in arms:
            r=score(s,a,z)
            assert r['D']==r['retarget']+r['enter_exit_attack']+r['move_stop']
            rows.append(r)
    totals={a:{k:sum(x[k]for x in rows if x['arm']==a)for k in rows[0]if k not in ('seed','arm')}for a in arms}
    print(json.dumps(totals,indent=1))
    if len(arms)==4:
        path=DST/'diagnostic'
        path.mkdir(exist_ok=True)
        with (path/'action_effect.csv').open('w')as fp:
            writer=csv.DictWriter(fp,list(rows[0]));writer.writeheader();writer.writerows(rows)
        (path/'action_effect.json').write_text(json.dumps(totals,indent=2)+'\n')
if __name__=='__main__':main()
