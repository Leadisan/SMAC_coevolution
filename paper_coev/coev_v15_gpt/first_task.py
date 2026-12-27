"""Prepare only the common first demand from the completed, paired exploration data."""
from concurrent.futures import ThreadPoolExecutor
from .run_v15 import (
    seed_dir,read,load_panel_v15,assert_paired,require,sanitize_program_v15,default_k0_program_v15,
    DualSkillArchiveV15,K0_NEURAL_SKILLS_V15,llm_propose_skill_v15
)
from .supervise import SEEDS,inputs

def first(s):
    d=seed_dir(s)
    x=read(d/"k0/k0_explore_120.json")
    assert_paired(x,read(seed_dir(SEEDS[0])/"k0/k0_explore_120.json"))
    require(len(x["episodes"])==x["n"]==120 and x["panel_sha256"]==load_panel_v15("dev_explore_120")["sha256"],"incomplete input")
    return llm_propose_skill_v15(f"s{s}_shared_first",sanitize_program_v15(default_k0_program_v15()),x,
                                DualSkillArchiveV15(K0_NEURAL_SKILLS_V15),{},d,myopic_mode=False)
if __name__=="__main__":
    inputs()
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(first,SEEDS))
