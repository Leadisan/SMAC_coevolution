#!/bin/bash
# Greedy evaluation of a weights snapshot of one arm against the baseline on whole games.
# Usage: eval2.sh <arm> <snapshot> <panel> <count> <workers>
cd "$(dirname "$0")/../trials" && source sc2env.sh
arm=$1; snap=$2; panel=$3; count=$4; workers=${5:-10}
case $arm in hist|histshuf) feat=$arm ;; *) feat=memless ;; esac
prior=$(cat "../rl/runs/$arm/prior.txt")
name="rl2_${arm}_${snap}_${panel}"
rm -rf "games/$panel/$name" "arms/$name.json"
$PY run.py register $name ../skills/rlpolicy2.py "$arm/$snap|feat=$feat|prior=$prior|sample=off" ../skills/rlpolicy2.py ../rl/rlnet2.py ../rl/rlfeat2.py ../skills/support11.py ../skills/muster7.py ../skills/muster6.py ../skills/support.py ../skills/muster3.py ../skills/fm/policy_fm3.py ../skills/fm/combat_glm2.cpp ../skills/fm/combat_glm2.so ../team_tactics/split_muster_v4.py ../team_tactics/staged_v4.py ../team_tactics/policy_param.py ../team_tactics/muster2.py ../team_tactics/staged.py ../team_tactics/rotation.py ../team_tactics/policy.py ../skills/opening_config.py "../rl/runs/$arm/weights/$snap.npz" || exit 1
./runall.sh "$panel" "$name" "$workers" 1 "$count" 2>&1 | tail -1
$PY - "$name" "$panel" "$arm" "$snap" <<'PY'
import sys,lib,math
name,panel,arm,snap=sys.argv[1:5]
def signp(k,n): return min(1.0,2*sum(math.comb(n,j) for j in range(min(k,n-k)+1))/2**n) if n else 1.0
won=lambda g:g['outcome']=='win'
A={g['index']:g for g in lib.panel(panel,'s2_len64')};B={g['index']:g for g in lib.panel(panel,name)}
ks=[k for k in B if k in A]
r=sum(won(B[k]) and not won(A[k]) for k in ks);l=sum(not won(B[k]) and won(A[k]) for k in ks)
dev=sum(1 for k in ks for q in B[k]['rows'] for c in (q['tactic'] or {}).get('rl',{}).get('changed',[]) if isinstance(c,list) and len(c)==3);ub=sum(5*len(B[k]['rows']) for k in ks)
disp=lambda S:(sum(1 for k in S if B[k]['roster']['dispersed']),sum(1 for k in S if B[k]['roster']['dispersed'] and not won(B[k])),sum(1 for k in S if B[k]['roster']['dispersed'] and not won(A[k])))
print('EVAL %-8s %-9s %-5s n=%d: baseline %d -> policy %d | rescued %d lost %d net %+d p=%.2f | deviating unit-beats %.2f%% | dispersed n/L_base/L_policy %d/%d/%d'%(arm,snap,panel,len(ks),sum(won(A[k]) for k in ks),sum(won(B[k]) for k in ks),r,l,r-l,signp(min(r,l),r+l),100*dev/ub,*disp(ks)))
PY
