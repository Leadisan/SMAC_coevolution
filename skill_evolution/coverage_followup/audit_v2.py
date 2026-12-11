"""Audit-only repair: reconstruct exact CLI kwargs, including explicit false flags.

The frozen execution and original analysis files are not edited. This adapter
fixes offline constructor serialization, not comparisons, labels or thresholds.
"""
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from skill_evolution import pilot as p
from skill_evolution.coverage_followup import analysis
from skill_evolution.coverage_followup.study import write


def audit(study,split):
    study=Path(study).resolve();protocol=p.read(study/'protocol.json')
    kwargs=None
    if protocol['phase']=='h1':
        args=p.runner.parser().parse_args(['run',*protocol['flags'],'--manifest',str(study/(split+'.json')),
                                           '--output-dir',str(study/'unused_offline_output')])
        kwargs=p.skill_runtime.manager_configuration(args)['manager_kwargs']
        analysis.PRESET=kwargs
    result=analysis.audit(study,split)
    result['audit_revision']={'adapter_sha256':p.sha(__file__),
        'frozen_analysis_sha256':p.sha(analysis.__file__),'exact_replay_manager_kwargs':kwargs,
        'reason':'v1 offline preset omitted explicit false combat flags, causing memory serialization mismatch; reconstruct actual CLI constructor.',
        'execution_modified':False,'outcome_or_comparison_rule_changed':False}
    return result

if __name__=='__main__':
    q=argparse.ArgumentParser(description=__doc__);q.add_argument('--study',type=Path,required=True);q.add_argument('--split',required=True)
    a=q.parse_args();r=audit(a.study,a.split);write(a.study/(a.split+'_audit.json'),r)
    print(json.dumps({k:r[k] for k in ('status','games','command_acceptance_passed','summary')},ensure_ascii=False,indent=2))
