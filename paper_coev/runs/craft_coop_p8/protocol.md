# Craftax-Coop Round 8 Protocol (`gemini-4-neon-high`)
- Fresh seed pairs: `30201, 30202` (4 teams: 2 early miner, 2 late miner), excluding all `craft_coop_p7` train/eval IDs.
- Arms: `f00, f01, f10, f11, open, early, ppo, stats` (same equal budget per path: 3 rounds x 3 batches x 1024 eps x 18 ticks).
- Top-level coach: `provider="agy", model="gemini-4-neon-high"`, `max_workers=4`, 8 calls/team (`f00` at round 3 reuses round 2 unchanged without extra call) = 32 total calls.
- Test panel: 2,048 fresh held-out layouts x 4 teams = 8,192 paired ID games + 8,192 paired OOD games per arm.
