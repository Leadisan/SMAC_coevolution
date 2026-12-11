"""Freeze the moving-rescue replication without inspecting the other arm on this panel."""
from run import HERE, native, link
BASE=HERE.parent/'tactics/confirmation_300'
split='F300';a='rotate2'
assert native.sha(native.arm_path('split_muster'))==native.sha(BASE/'arms/split_muster.json')
link(BASE/'manifests'/f'{split}.json',native.manifest(split))
link(BASE/'games'/split/'split_muster',HERE/'games'/split/'split_muster')
native.write(HERE/'formal_lock.json',dict(split=split,n=300,arm=a,source=native.sha(native.arm_path(a)),
    manifest_sha=native.sha(native.manifest(split)),controls='Frozen original split_muster, shared with the parallel formation experiment, no outcome from the formation study used for this selection.',
    primary='Paired whole games, exact two-sided. Also examine positive four-decision paired net exchange, shots and individual survival. No change to controller on this panel.',
    rationale='The strict rotation gave a small +3/-1 independent win tally in H100; development short exchanges were positive. Replicate on the previously unseen F300 panel before concluding.',
    expected_control='shared baseline only; formation and rotation are evaluated individually and never stacked',utc=native.utc()))
