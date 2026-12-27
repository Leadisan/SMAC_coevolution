"""Non-benchmark integration test for the three 6v6 runner types."""
from .run_v15 import (STUDY_ROOT as OUT,Exclusions,build_fresh_panel,require,read,seed_dir,torch,
                      Path,_next_ledger_dir,eval_v15_program,default_k0_primitive_program_v15,load_v41_model,
                      ContextSkillCoordinatorV71,assert_paired,save_json,load_panel_v15)
from .batches import SixBatches


def main():
    folder=OUT/"integration_6"
    ex=Exclusions()
    for label in read(OUT/"protocol.json")["panels"]:
        for c in load_panel_v15(label)["cases"]:
            ex.add(c)
    print("Distinct cases/configurations/seeds",len(ex.ids),len(ex.configs),len(ex.seeds))
    hist=Exclusions.historical()
    panel=build_fresh_panel(hist,"v15g_nonstudy_6_smoke",159812300,2,n_units=6)
    require(not any(ex.contains(c) for c in panel["cases"]),"integration overlap")
    save_json(folder/"nonstudy.json",panel)
    d=seed_dir(8100)
    base=read(d/"k0/state.json")
    gen=read(d/"arm_geneq/state.json")
    torch.set_num_threads(1)
    dev=torch.device("cuda:3")
    torch.cuda.set_device(dev)
    vec=SixBatches(2,_next_ledger_dir(folder,"smoke_6"),150,6)
    try:
        a=eval_v15_program(vec,panel,default_k0_primitive_program_v15(),{},None,device=dev,record_step_digest=False)
        b=eval_v15_program(vec,panel,base["k0_program"],base["skill_to_slot"],Path(base["k0_ckpt"]),device=dev,record_step_digest=False)
        bb=load_v41_model(Path(gen["final_ckpt"]),dev)[0].eval()
        coord=ContextSkillCoordinatorV71(bb,{},[],vec.n_envs,dev,race="protoss",history_mode="inherit")
        c=vec.evaluate_panel(panel,coord,column="dev_eval")
        assert_paired(a,b)
        assert_paired(a,c)
        for name,r in zip(["prim","k0","gen"],[a,b,c]):
            save_json(folder/(name+".json"),r)
        print("6v6 three-way paired smoke",len(a["episodes"]),vec.counts())
    finally:
        vec.close()

if __name__=="__main__":
    main()
