"""CPU-only counterexamples. Fixed historical weights, synthetic observations, no win-rate inference."""
import torch
import numpy as np
from audit import v, P, read, check, HERE, save_json
from paper_coev.coev_v6.test_v6 import _make_synth_obs
from paper_coev.coev_v6.trainer import FunctionalSkillTrainEnv
from paper_coev.coev_v6.contracts import FunctionalSkillWindow, extract_ally_xy_vit, check_trigger_predicate


def obs(hp,dist=0.35,spread=2.):
    return _make_synth_obs(ally_vits=hp,enemy_dist=dist,ally_spread=spread)


def mask_probe():
    contract=read(P/"decisions/adaptive_contract_r2.json")
    o=obs((1,1,1,0,0))
    fire,pid=check_trigger_predicate(contract,o,{},34,True,False)
    check(fire and pid is None,"unexpected failure to activate")
    window=FunctionalSkillWindow(contract,o)
    env=FunctionalSkillTrainEnv.__new__(FunctionalSkillTrainEnv)
    env.contract=contract
    env.train_role="primary"
    alive=extract_ally_xy_vit(o,"protoss")[2].tolist()
    masked=env._active_train_mask(window).astype(bool).tolist()
    _,_,info=window.step(obs((1,1,0,0,0)),False)
    check(sum(alive)==3 and sum(masked)==5 and info["team_hp_drop"]==0.0,"counterexample changed")
    return dict(alive_at_entry=alive,ppo_role_mask=masked,alive_after=2,measured_team_hp_drop=info["team_hp_drop"],
                fixed_entry_denominator_drop=1/3)


@torch.no_grad()
def memory_probe():
    # Exactly the same backbone for all calls. The only interventions are on input memory.
    model=v.load_v41(v.BACKBONE_CKPT)
    settings=[(d,s) for d in (0.15,0.25,0.35,0.45,0.55) for s in (1.,2.,4.,6.,8.,10.)]
    n=len(settings)
    ids=torch.eye(5).repeat(n,1)
    def inputs(hp):
        o=torch.from_numpy(np.stack([obs(hp,d,s) for d,s in settings])).reshape(-1,model.obs_dim)
        avail=torch.zeros(n,5,11)
        avail[:,:,1:8]=1
        for i,x in enumerate(hp):
            if not x:
                avail[:,i]=0
                avail[:,i,0]=1
        return o,avail.reshape(-1,11)
    h=torch.zeros((1,n*5,model.hidden_dim))
    prev=torch.zeros(n*5,11)
    for t in range(8):
        o,a=inputs((1.,.95,.8,.7,.65))
        acts,_,_,h,_=model.act_step(o,a,prev,ids,h,deterministic=True)
        prev=torch.nn.functional.one_hot(acts,11).float()
    o,a=inputs((.90,.8,.65,0.,0.))
    alive=a[:,0]==0
    def scores(hid,la):
        logits,_=model._encode_actor(model.build_actor_input(o,la,ids).unsqueeze(0),hid)
        return logits.squeeze(0).masked_fill(a<.5,-1e9).softmax(-1)[alive]
    def diffs(p,q):
        return dict(different_argmax=int((p.argmax(-1)!=q.argmax(-1)).sum()),
                    max_abs_probability_change=round(float((p-q).abs().max()),5),
                    mean_total_variation=round(float(.5*(p-q).abs().sum(-1).mean()),5))
    base=scores(h,prev)
    deploy=scores(torch.zeros_like(h),prev)
    train=scores(torch.zeros_like(h),torch.zeros_like(prev))
    return dict(n_synthetic_groups=n,n_live_agent_inputs=int(alive.sum()),prefix_length=8,
                continuous_vs_zero_hidden_same_prev=diffs(base,deploy),
                deploy_vs_train_zero_hidden_different_prev=diffs(deploy,train),
                continuous_vs_inherited=diffs(base,scores(h.clone(),prev.clone())))


if __name__=="__main__":
    torch.set_num_threads(1)
    out=dict(scope="Synthetic inputs only. Not a simulator outcome or estimate of effect size.",
             mask=mask_probe(),history=memory_probe())
    print(out)
    save_json(HERE/"checks.json",out)
