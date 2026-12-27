# BiCoSkill P12 · SMACv2 Two-Wave Sequential Attrition & Clean T/D Co-Evolution

- **Upper-level LLM**: `gemini-4-neon-high` (`provider="agy"`, sandboxed zero-tool CLI with full SHA-256 prompt/schema/event/response audit).
- **Task**: Native SC2 `10gen_protoss` Two-Wave Sequential Attrition (`TwoWaveObs`, exogenous Wave-2 arrival when Wave 1 clears or `t >= WAVE2_DEADLINE`, zero scripted skill unlocks, real HP/shield/position/cooldown carry-over).
  - **ID (`2s2z1c` vs `2s2z1c`)**: 3 fragile forward units (`lead == 1`, no Colossus forward) face immediate ambush by Wave 1 (`2 Zealots + 1 Stalker`); 2 rear allies (`1 Stalker + 1 Colossus`) start separated in the far west; Wave 2 (`1 Enemy Colossus + 1 Enemy Stalker`) arrives on the flank.
  - **OOD (`3s1z1c` vs `3s1z1c` + unseen same-side Wave-2 flank)**: Simultaneous unit-composition shift and spatial wave-angle shift.
- **Four Structural Upgrades over P9–P11**:
  1. **Exogenous Sequential Attrition**: Breaks P11's 99.6% Wave-2 survival saturation without artificial skill-gated unlocks.
  2. **Purely Local Relational DSL (`features.py`)**: Adds beneficiary binding (`wx, wy, wdist, whp`, `fx, fy`), Colossus/splash awareness (`colossus, ecol, tcol, clump`), teammate target-range overlap (`focus`), and move opportunity-cost (`approach`) strictly from agent's own 92-dim local observation.
  3. **Clean T/D Separation**: Removes `T.priority` zero-RL hand-coded controllers; `T` strictly reorganizes learned RL skills (`revise_gate`, `route`), while `D` (`invent`) adds zero-initialized contextual RL features (`CTX_DIM=24`).
  4. **Closed-Loop Scope Calibration Before Blind Eval**: `R1(D1) -> R2(T2 + D2) -> R3(T3 + PPO Co-Adaptation)` with full per-skill paired `skill_loo` (`delta_total, delta_near, delta_far, delta_w2_4p, saved, lost`), ensuring every invented skill is scope-calibrated and co-adapted before blind evaluation.
- **Arms (`7` trained arms + `base` + `3` frozen knockouts)**:
  - `base`, `ippo` (decentralized critic), `ppo` (centralized CTDE MAPPO), `00`, `01`, `10`, `open`, `11`, plus `noD`, `noT`, `neither`.

## Execution

```bash
cd /home/ubuntu/yunpan/RSI-STAR
bash paper_coev/smac_p12/lanes.sh play 9
bash paper_coev/smac_p12/lanes.sh train 9 &
bash paper_coev/smac_p12/ask.sh &
bash paper_coev/smac_p12/finish.sh
```
