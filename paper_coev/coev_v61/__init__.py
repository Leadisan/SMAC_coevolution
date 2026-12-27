"""BiCoSkill V6.1: Audited Functional Multi-Agent Skill Co-Evolution (P0 -> P1 -> P2 -> P3).

Fixes all four implementation & feedback defects identified in `20261216_v6_audit`:
  1. Exact Warm History Inheritance: both GRU hidden states (`h_a`, `h_c`) and `last_act` are
     inherited identically across train and deploy at mid-battle skill entry (`0` action diffs
     under identical weights!).
  2. Alive-Intersected Role Training Masks: dead agents NEVER enter role masks, advantage
     normalization, or policy loss denominators at any step t.
  3. Fixed-Entry-Denominator Team Vitality Loss + Explicit Casualty Counter: losing a full-HP
     ally registers exact `1 / init_alive_count` drop (never `0.0`).
  4. Closed-Loop Candidate Feedback Memory: every round passes BOTH deployed failure diagnostics
     AND prior candidate outcomes (saved/lost/exit reasons/overlap/unsolved failures) to the next
     round's LLM—even when a candidate is rejected!
"""
