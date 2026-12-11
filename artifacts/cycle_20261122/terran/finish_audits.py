"""Produce comparison artifacts as soon as all covered native replays exist."""
import subprocess,sys,json
from pathlib import Path
P=Path(__file__).parent
JOBS=[('R1_endgames.json',['specialist_audit.py']),('R1_shot_timing_matrix.json',['r002_contrasts.py']),('R1_repeated_vs_single.json',['shot_study.py']),('R2_training_seeds.json',['training_seed_check.py']),('R3_comparisons.json',['later_outcomes.py']),('R3_risk_validation.json',['final_dev_comparison.py','R3']),('R4_late_validation.json',['final_dev_comparison.py','R4']),('B_confirmation.json',['confirm.py','B','join_line']),('B_revision_vs_first.json',['confirm.py','B','join_line','enroll_roster1','B_revision_vs_first.json'])]
JOBS += [(f'{stage}_ground_returns.json',['ground_results.py',stage]) for stage in ['R1','R2','R3','R4','R5']]
JOBS += [(f'{st}_{arm}_mechanism.json',['phase_audit.py',st,arm]) for st in ['R1','R3','R4','R5'] for arm in ['first_contact','contest_heal'] if st!='R1' or arm=='first_contact']
if __name__=='__main__':
    for f,cmd in JOBS:
        if (P/f).exists():continue
        with (P/'audit_pending.log').open('a') as out:
            test=subprocess.run([sys.executable,*cmd],cwd=P,stdout=out,stderr=out)
        if test.returncode==0: print(f)
    subprocess.run([sys.executable,'report.py'],cwd=P,check=True)
