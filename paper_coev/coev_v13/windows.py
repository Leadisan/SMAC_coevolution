"""Summaries over all outcomes plus deterministic, unpaired PPO samples."""
from collections import defaultdict, Counter
from .evidence import tel
from . import atlas

def profile(rows):
    buckets=defaultdict(Counter)
    for episode in rows['episodes']:
        frames=tel(episode)['trace']
        col=tel(episode)['opening_cell'].split('_')[0]+('_win' if episode['won'] else '_loss')
        counts=buckets[col]
        counts['games']+=1
        for t,f in enumerate(frames[:-1]):
            live=[i for i,hp in enumerate(f['hp']) if hp>0]
            commands=Counter(f['commands'][i] for i in live if f['commands'][i]>=6)
            if f['joint']>=2:
                counts['common_target_frames']+=1
                counts['no_joint_command']+=int(max(commands.values(),default=0)<2)
            for i in live:
                owner=f['roles'][i]
                if f['legal'][i] and f['commands'][i]<6:
                    counts['legal_but_not_commanded_'+owner]+=1
                if not t:continue
                prev=frames[t-1]['roles'][i]
                if owner==prev:continue
                key=prev+'>'+owner
                counts[key+'_switches']+=1
                if t+4>=len(frames):
                    counts[key+'_short']+=1
                    continue
                counts[key+'_death4']+=int(frames[t+4]['hp'][i]<=0)
                counts[key+'_attack4']+=int(any(v['commands'][i]>=6 for v in frames[t:t+4]))
    return dict(note='Descriptive counts only, no causal credit. Repeated switches count. Short = less than four followup steps. Death4 and attack command in next four cover nonshort switches. Joint refers to common legal reach. Never infer cooldown.',
                by_layout_outcome=dict(buckets))

def supplements(training):
    """Always expose actual exploratory behavior even if survey chooses only final evaluations."""
    if not training:return {}
    key=max(k for k in training if k.startswith('train'))
    eps=training[key]['archive']['episodes']
    q=[]
    for win in (True,False):
        eligible=[e for e in eps if e['win']==win and key[-1] in e['entries']]
        if eligible:q.append(dict(source=key,index=eligible[len(eligible)//2]['i']))
    return atlas.retrieve({}, {key:training[key]},q) if q else {}

