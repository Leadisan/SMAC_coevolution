#!/usr/bin/env bash
set -euo pipefail
export PYTHONNOUSERSITE=1

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ADAPTER_DIR="${ROOT_DIR}/SMAC_skills/sc2_skill_adapter"
PYTHON="${ADAPTER_DIR}/.venv/bin/python"
SEED="${SMAC_SMOKE_SEED:-7001}"
STAMP="$(date +%Y%m%dT%H%M%S)"
OUTPUT_ROOT="${ROOT_DIR}/artifacts/smac_skills/smoke_${STAMP}_seed${SEED}"
MANIFEST="${OUTPUT_ROOT}/manifest.json"
NEAREST_DIR="${OUTPUT_ROOT}/nearest"
SKILL_DIR="${OUTPUT_ROOT}/adaptive_skill"

if [[ ! -x "${PYTHON}" ]]; then
  printf 'ERROR: missing adapter environment. Run ./install_smac_skills.sh first.\n' >&2
  exit 1
fi

export SC2PATH="${ROOT_DIR}/StarCraftII"
export PYTHONPATH="${ADAPTER_DIR}"

mkdir -p "${OUTPUT_ROOT}"
"${PYTHON}" "${ADAPTER_DIR}/run.py" check
"${PYTHON}" "${ADAPTER_DIR}/run.py" scenarios \
  --size 5 \
  --race protoss \
  --episodes 1 \
  --seed "${SEED}" \
  --unit-balance original \
  --output "${MANIFEST}"

"${PYTHON}" "${ADAPTER_DIR}/run.py" run \
  --method nearest \
  --sc2-path "${SC2PATH}" \
  --manifest "${MANIFEST}" \
  --output-dir "${NEAREST_DIR}"

"${PYTHON}" "${ADAPTER_DIR}/run.py" run \
  --method adaptive-skill \
  --skill-mode always \
  --skill-version current \
  --sc2-path "${SC2PATH}" \
  --manifest "${MANIFEST}" \
  --output-dir "${SKILL_DIR}"

OUTPUT_ROOT="${OUTPUT_ROOT}" "${PYTHON}" - <<'PY'
import json
import os
from pathlib import Path

root = Path(os.environ["OUTPUT_ROOT"])
records = {}
manifest_hashes = set()
initial_state_hashes = set()
observation_source_hashes = set()
for label in ("nearest", "adaptive_skill"):
    run_dir = root / label
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    episode = json.loads((run_dir / "episodes.json").read_text(encoding="utf-8"))[0]
    assert summary["status"] == "complete", (label, summary)
    assert summary["error"] is None, (label, summary["error"])
    assert summary["completed_episodes"] == summary["expected_episodes"] == 1
    assert (run_dir / "events.jsonl").stat().st_size > 0
    assert list((run_dir / "replays").glob("*.SC2Replay"))
    manifest_hashes.add(summary["manifest_sha256"])
    initial_state_hashes.add(episode["initial_state_sha256"])
    observation_source_hashes.add(
        run["source_hashes"]["../smacv2/smacv2/env/starcraft2/starcraft2.py"]
    )
    records[label] = {
        "outcomes": summary["outcomes"],
        "steps": episode["steps"],
        "rule_controller_executed": run["rule_controller_executed"],
    }

assert len(manifest_hashes) == 1, manifest_hashes
assert len(initial_state_hashes) == 1, initial_state_hashes
assert observation_source_hashes == {
    "c057257ee7d154cabd9edab4251394b5e746364a6ecedf14d3ade0d9cad81594"
}, observation_source_hashes
assert records["nearest"]["rule_controller_executed"] is False
assert records["adaptive_skill"]["rule_controller_executed"] is True

report = {
    "status": "PASS",
    "scope": "real SC2 launch, paired manifest, legal observation/action loop, terminal artifacts",
    "manifest_sha256": manifest_hashes.pop(),
    "initial_state_sha256": initial_state_hashes.pop(),
    "observation_source_sha256": observation_source_hashes.pop(),
    "runs": records,
    "evidence_dir": str(root),
    "claim_limit": "one smoke episode per method; not comparative performance evidence",
}
(root / "smoke_report.json").write_text(
    json.dumps(report, indent=2) + "\n", encoding="utf-8"
)
print(json.dumps(report, indent=2))
PY
