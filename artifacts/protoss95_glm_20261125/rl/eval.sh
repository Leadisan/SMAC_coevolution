#!/bin/bash
# Greedy evaluation of a weights snapshot against the baseline on whole games. Usage: eval.sh <snapshot> <panel> <count> <workers>
cd "$(dirname "$0")/../trials" && source sc2env.sh
snap=$1; panel=$2; count=$3; workers=${4:-10}
arm="rl_${snap}_${panel}"
rm -rf "games/$panel/$arm"
$PY run.py register $arm ../skills/rlpolicy.py "${snap}|prior=${PRIOR:-4.2}|sample=off" ../skills/rlpolicy.py ../rl/rlnet.py ../rl/rlfeat.py ../skills/support11.py ../skills/muster7.py ../skills/muster6.py ../skills/support.py ../skills/muster3.py ../skills/fm/policy_fm3.py ../skills/fm/combat_glm2.cpp ../skills/fm/combat_glm2.so ../team_tactics/split_muster_v4.py ../team_tactics/staged_v4.py ../team_tactics/policy_param.py ../team_tactics/muster2.py ../team_tactics/staged.py ../team_tactics/rotation.py ../team_tactics/policy.py ../skills/opening_config.py "../rl/weights/$snap.npz" || exit 1
./runall.sh "$panel" "$arm" "$workers" 1 "$count" 2>&1 | tail -1
$PY - "$arm" "$panel" <<'PY'
import sys,lib,math
arm,panel=sys.argv[1],sys.argv[2]
def signp(k,n): return min(1.0,2*sum(math.comb(n,j) for j in range(min(k,n-k)+1))/2**n) if n else 1.0
won=lambda g:g['outcome']=='win'
A={g['index']:g for g in lib.panel(panel,'s2_len64')};B={g['index']:g for g in lib.panel(panel,arm)}
ks=[k for k in B if k in A]
r=sum(won(B[k]) and not won(A[k]) for k in ks);l=sum(not won(B[k]) and won(A[k]) for k in ks)
dev=sum(sum(len((q['tactic'] or {}).get('rl',{}).get('changed',[])) for q in B[k]['rows']) for k in ks);ub=sum(5*len(B[k]['rows']) for k in ks)
print('EVAL %s on %s (n=%d): baseline %d -> policy %d | rescued %d lost %d net %+d p=%.2f | deviating unit-beats %.1f%%'%(arm,panel,len(ks),sum(won(A[k]) for k in ks),sum(won(B[k]) for k in ks),r,l,r-l,signp(min(r,l),r+l),100*dev/ub))
PY
