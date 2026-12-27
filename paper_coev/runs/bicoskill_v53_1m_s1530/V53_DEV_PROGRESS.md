# BiCoSkill V5.3 开发阶段进度表（`dev_200`, n=200）

| Arm | Round | Steps | `init_from` | `domain` | `fw` | Single Model (`dev_200`) | Routed Library (`dev_200`) | Route Map |
|---|---:|---:|---|---|---:|---:|---:|---|
| `shared` | R1 | 122,312 | `dsl_bc` | `all` | 0 | 130/200 (65.0%) | 130/200 (65.0%) | all→`v1` |
| `fixed` | R2 | 269,768 | `v1` | `all` | 0 | 142/200 (71.0%) | — | `—` |
| `fixed` | R3 | 417,224 | `v2` | `all` | 0 | 145/200 (72.5%) | **148/200 (74.0%)** | `cob:v3, com:v1, spb:v3, spm:v3` |
| `fixed` | R4 | 564,680 | `v3` | `all` | 0 | 160/200 (80.0%) | — | `—` |
| `fixed` | R5 | 712,136 | `v4` | `all` | 0 | 156/200 (78.0%) | — | `—` |
| `fixed` | R6 | 859,592 | `v5` | `all` | 0 | 161/200 (80.5%) | — | `—` |
| `fixed` | R7 | 1,007,048 | `v6` | `all` | 0 | 154/200 (77.0%) | **164/200 (82.0%)** | `cob:v4, com:v4, spb:v6, spm:v6` |
| `heuristic` | R2 | 269,768 | `v1` | `spread_balanced` | 12 | 143/200 (71.5%) | **152/200 (76.0%)** | `cob:v1, com:v1, spb:v2, spm:v2` |
| `heuristic` | R3 | 417,224 | `v2` | `spread_balanced` | 12 | 150/200 (75.0%) | **155/200 (77.5%)** | `cob:v3, com:v3, spb:v3, spm:v2` |
| `heuristic` | R4 | 564,680 | `v1` | `compact_balanced` | 12 | 130/200 (65.0%) | **159/200 (79.5%)** | `cob:v4, com:v3, spb:v3, spm:v2` |
| `heuristic` | R5 | 712,136 | `v4` | `compact_balanced` | 12 | 120/200 (60.0%) | **159/200 (79.5%)** | `cob:v4, com:v3, spb:v3, spm:v2` |
| `heuristic` | R6 | 859,592 | `v4` | `compact_balanced` | 12 | 131/200 (65.5%) | **159/200 (79.5%)** | `cob:v4, com:v3, spb:v3, spm:v2` |
| `heuristic` | R7 | 1,007,048 | `v4` | `compact_balanced` | 12 | 135/200 (67.5%) | **162/200 (81.0%)** | `cob:v7, com:v7, spb:v3, spm:v2` |
| `guided` | R2 | 269,768 | `v1` | `spread_balanced` | 16 | 133/200 (66.5%) | **138/200 (69.0%)** | `cob:v1, com:v1, spb:v2, spm:v2` |
| `guided` | R3 | 417,224 | `v2` | `spread_balanced` | 16 | 151/200 (75.5%) | **151/200 (75.5%)** | `cob:v3, com:v3, spb:v3, spm:v3` |
| `guided` | R4 | 564,680 | `v3` | `compact_balanced` | 16 | 148/200 (74.0%) | **157/200 (78.5%)** | `cob:v4, com:v3, spb:v3, spm:v4` |
| `guided` | R5 | 712,136 | `v3` | `spread_balanced` | 16 | 144/200 (72.0%) | **159/200 (79.5%)** | `cob:v4, com:v3, spb:v5, spm:v4` |
| `guided` | R6 | 859,592 | `v5` | `spread_balanced` | 16 | 134/200 (67.0%) | **159/200 (79.5%)** | `cob:v4, com:v3, spb:v5, spm:v4` |
| `guided` | R7 | 1,007,048 | `v4` | `spread_melee` | 16 | 153/200 (76.5%) | **159/200 (79.5%)** | `cob:v4, com:v7, spb:v7, spm:v7` |
