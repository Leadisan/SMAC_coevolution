#!/bin/bash
set -euo pipefail
cd /home/ubuntu/yunpan/RSI-STAR
O=paper_coev/runs/bicoskill_v9_1m_s2100
test ! -e "$O/study.sha256"
test ! -e "$O/test_lock.json"
sha256sum --quiet -c "$O/stage1.sha256"
sha256sum --quiet -c "$O/replicas.sha256"
sha256sum paper_coev/coev_v9/*.py paper_coev/coev_v9/*.sh \
    paper_coev/{protocol,config,vec_env,sc2_worker_proc}.py \
    paper_coev/coev_v5/{llm_driver,ledger_env,protocol_v5}.py \
    paper_coev/{coev_v4/skills_v4,coev_v41/networks_v41,coev_v51/stage2_multirole,coev_v52b/stats,coev_v53/study_v53,coev_v6/contracts,coev_v61/contracts_v61,coev_v71/run_v71_1m,coev_v71/diagnostics_v71,coev_options/options,diagnostics/skill_worker_20261210}.py \
    baselines/repos/smacv2/smacv2/env/starcraft2/starcraft2.py \
    "$O"/panels/unit_*.json "$O"/{stage1.sha256,replicas.sha256,unit_lock.json,METHOD.md,study_tests.log} \
    "$O"/preflight/{v9_runtime/accepted.json,real/check.json,waves/corrected_parity.json,paired_training/check.json} > "$O/study.sha256"
