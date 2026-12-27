from paper_coev.coev_v9.upper import *
from paper_coev.coev_v9.stage1 import BASE_NEURAL_SKILLS_V9 as skills
s=skill_task_v9_schema(skills)
task=query("task_schema","Offline synthetic interface check. No experimental data. Produce a feasible isolated ally rescue task for spread_balanced only. Use isolated_ally and nearest_ally_to_isolated, require_isolated_ally true, any phase. JSON only. No tools.",s,lambda a:validate_skill_task_v9(a,skills),folder=DIR/"preflight")
s=tactical_program_v9_schema(skills)
ans=query("plan_schema","Offline synthetic interface check. No experimental data. Make one minimal tactical program with one rule assigning remaining_allies to focus fire at any phase. JSON only. No tools.",s,folder=DIR/"preflight")
print(task['skill_name'],ans['candidate_programs'][0]['plan_name'])
