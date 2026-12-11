"""Torch-free paired option evidence; public observations and whole-game units.

Source manifests certify recorded frozen versions, not the current working tree.
Wilson intervals describe a single arm's Bernoulli rate. Paired differences and
interactions use jointly resampled openings, never independent arm resampling.
"""
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np

from .paths import configure_runtime
configure_runtime()
from .diagnostics import mcnemar_exact


def canonical_hash(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':'),
                                    ensure_ascii=True, allow_nan=False).encode()).hexdigest()


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require_hash(value, name):
    if not isinstance(value, str) or not re.fullmatch('[0-9a-f]{64}', value):
        raise ValueError('missing/invalid '+name)
    return value


@dataclass
class EvaluationEpisode:
    path: Path
    metadata: dict
    arrays: dict

    @property
    def key(self):
        return self.metadata['training_seed'], self.metadata['sc2_seed']

    @property
    def won(self):
        return self.metadata['outcome'] == 'win'

    @property
    def windows(self):
        return self.metadata['window_events']


def event_field(event, key):
    aliases = dict(entry_step='enter_step', end_step='exit_step', reason='exit_reason',
                   handover_attackable_ratio='handover_attackable_fraction')
    value = event.get(key, event.get(aliases.get(key, key)))
    return value


def public_frame_hash(arrays,t):
    fields=('allies','enemies','summary','global','legal','alive','enemy_mask',
            'prev_exec_action','self_geometry','ally_edges','enemy_edges')
    return canonical_hash({key:np.asarray(arrays[key])[t].tolist() for key in fields})


def public_entry_from_arrays(arrays,t,cell):
    """Reconstruct the scheduler's advertised public predicates, no hidden data."""
    alive=arrays['alive'][t].astype(bool);seen=arrays['enemy_mask'][t].astype(bool)
    own=arrays['allies'][t];foe=arrays['enemies'][t]
    kinds=own[:,:3].argmax(-1);enemy_kinds=foe[:,:3].argmax(-1)
    banes=seen&(enemy_kinds==2)
    attack=arrays['legal'][t,:,6:].astype(bool)
    ready=alive&(kinds==1)&(own[:,8]>.5)&(own[:,7]*32<=4)&(attack&banes[None]).any(-1)
    pairs=alive[:,None]&alive[None,:]&~np.eye(5,dtype=bool)
    foe_pairs=alive[:,None]&banes[None,:]
    distances=arrays['enemy_edges'][t,...,2]*16
    hp=foe[:,5]*np.array([35.,90.,30.])[enemy_kinds]
    killable=any(hp[e]<=12.*min(2,int((ready&attack[:,e]).sum()))+.1 for e in np.flatnonzero(banes))
    return dict(opening_cell=cell,entry_bane_dist=float(distances[foe_pairs].min()) if foe_pairs.any() else 99.,
                visible_bane_count=int(banes.sum()),ready_hydras_at_entry=int(ready.sum()),
                ally_clump_at_entry=float((arrays['ally_edges'][t,...,2]*16)[pairs].min()) if pairs.any() else 99.,
                bane_killable_soon=bool(killable))


def public_opening_from_arrays(arrays):
    alive=arrays['alive'][0].astype(bool)
    if not alive.all():raise ValueError('option evaluation lacks a complete five-unit opening')
    own=arrays['allies'][0]
    positions=own[:,3:5]*32
    spread=float(np.linalg.norm(positions[:,None]-positions[None,:],axis=-1).max())>6.
    bane=bool((own[:,:3].argmax(-1)==2).any())
    return ('spread' if spread else 'compact')+'|'+('has_baneling' if bane else 'no_baneling')


def _validate_arrays(arrays, meta):
    n = len(arrays['alive'])
    for key, shape in (('alive',(n,5)), ('enemy_mask',(n,5)), ('actions',(n,5)),
                       ('legal',(n,5,11)), ('option_active',(n,)), ('option_window_id',(n,)),
                       ('option_step',(n,))):
        if key not in arrays or arrays[key].shape != shape:
            raise ValueError('invalid episode tensor '+key)
    if n == 0 or meta['episode_steps'] != n:
        raise ValueError('invalid episode length')
    if not arrays['valid'].all() or not arrays['terminated'][-1] or arrays['terminated'][:-1].any():
        raise ValueError('evaluation requires complete unpadded episodes')
    if arrays['truncated'].any():
        raise ValueError('truncated evaluation cannot enter whole-game statistics')
    actions = arrays['actions']
    if actions.dtype.kind not in 'iu' or np.any((actions<0)|(actions>=11)):
        raise ValueError('invalid action')
    if (not np.take_along_axis(arrays['legal'],actions[...,None],-1).all()
            or np.any(actions[~arrays['alive'].astype(bool)] != 0)):
        raise ValueError('illegal recorded action')
    for key in ('allies','enemies','summary','ally_edges','enemy_edges'):
        if key not in arrays or not np.isfinite(arrays[key]).all():
            raise ValueError('missing/nonfinite public tensor '+key)
    if meta.get('actions_sha256') is not None:
        actual = hashlib.sha256(actions.astype('<i8').tobytes()).hexdigest()
        if actual != meta['actions_sha256']:
            raise ValueError('recorded action fingerprint mismatch')
    if (arrays.get('latent_z',np.empty(0)).shape!=(n,)
            or np.any(arrays['latent_z']!=meta['initial_latent_z'])):
        raise ValueError('evaluation latent changes within an episode')
    previous = 0
    expected_active=np.zeros(n,bool)
    for window in meta['window_events']:
        start, end = event_field(window,'entry_step'), event_field(window,'end_step')
        if type(start) is not int or type(end) is not int or not previous <= start < end <= n:
            raise ValueError('invalid/overlapping option windows')
        previous = end
        expected_active[start:end]=True
        if not np.array_equal(arrays['option_step'][start:end],np.arange(end-start)):
            raise ValueError('option step sequence disagrees with window events')
        if event_field(window,'reason') not in ('bane_eliminated','bane_exited','timeout','episode_end','policy_handover'):
            raise ValueError('invalid option termination reason')
        if not isinstance(window.get('entry_features'),dict):
            raise ValueError('missing public option entry features')
        for name in ('entry_public_sha256','entry_prefix_sha256'):
            require_hash(window.get(name),name)
        expected_prefix = hashlib.sha256(actions[:start].astype('<i8').tobytes()).hexdigest()
        if window['entry_prefix_sha256'] != expected_prefix:
            raise ValueError('window executed prefix fingerprint mismatch')
        if window['entry_public_sha256'] != public_frame_hash(arrays,start):
            raise ValueError('window public-frame fingerprint mismatch')
        expected=public_entry_from_arrays(arrays,start,meta['opening_cell'])
        for name,value in expected.items():
            recorded=window['entry_features'].get(name)
            if isinstance(value,float):
                if not isinstance(recorded,(float,int)) or not math.isclose(value,recorded,rel_tol=1e-5,abs_tol=2e-5):
                    raise ValueError('entry predicate disagrees with public tensors: '+name)
            elif recorded!=value:
                raise ValueError('entry predicate disagrees with public tensors: '+name)
    if (not np.array_equal(arrays['option_active'].astype(bool),expected_active)
            or np.any(arrays['option_step'][~expected_active]!=-1)):
        raise ValueError('option activity disagrees with window events')
    if not isinstance(meta['opening_cell'],str) or meta['opening_cell'] not in (
            'compact|has_baneling','spread|has_baneling','compact|no_baneling','spread|no_baneling','no_baneling'):
        raise ValueError('invalid public opening cell')
    if meta['opening_cell']!=public_opening_from_arrays(arrays):
        raise ValueError('opening cell differs from public initial geometry/roster')


def load_evaluations(paths):
    """Load strict frozen greedy option-evaluation shards, one per seed per arm."""
    if isinstance(paths,(str,Path)):
        paths = [paths]
    shards = []
    for source in map(Path,paths):
        shards += sorted(source.rglob('episode.npz')) if source.is_dir() else [source]
    if not shards or len(set(p.resolve() for p in shards)) != len(shards):
        raise ValueError('empty/duplicate evaluation sources')
    output, fingerprints = {}, {}
    from .zerg_option_shell import validate_schedule
    for path in shards:
        with np.load(path,allow_pickle=False) as data:
            meta = json.loads(str(data['metadata_json'].item()))
            arrays = {key:data[key].copy() for key in data.files if key not in ('metadata_json','model_sha256')}
        if (meta.get('race') != 'zerg' or meta.get('mode') != 'option_window'
                or meta.get('purpose') != 'evaluation' or meta.get('collection_mode') != 'option_eval'
                or meta.get('sampling') != 'greedy' or meta.get('library') not in ('K0','K1')):
            raise ValueError('expected frozen greedy option evaluation')
        if meta.get('outcome') not in ('win','loss','draw','timeout'):
            raise ValueError('invalid raw terminal outcome')
        for key in ('sc2_seed','training_seed'):
            if type(meta.get(key)) is not int or meta[key]<0:
                raise ValueError('invalid '+key)
        if (type(meta.get('num_latents')) is not int or meta['num_latents']<0
                or type(meta.get('initial_latent_z')) is not int
                or (meta['num_latents']==0 and meta['initial_latent_z']!=-1)
                or (meta['num_latents']>0 and not 0<=meta['initial_latent_z']<meta['num_latents'])):
            raise ValueError('invalid fixed latent evaluation identity')
        for name in ('schedule_sha256','library_sha256','model_sha256','expert_sha256',
                     'source_sha256','manifest_sha256','scenario_sha256','initial_state_sha256'):
            require_hash(meta.get(name),name)
        schedule = validate_schedule(meta['schedule_obj'])
        # Collectors use compact canonical JSON; accept the explicitly recorded
        # schema's ASCII serialization as well when it contains non-ASCII text.
        candidates = {canonical_hash(schedule), hashlib.sha256(json.dumps(schedule,sort_keys=True,
                      separators=(',',':'),allow_nan=False).encode()).hexdigest()}
        if meta['schedule_sha256'] not in candidates:
            raise ValueError('compiled schedule fingerprint mismatch')
        manifest_path = Path(meta['source_fingerprint']).resolve()
        if manifest_path not in fingerprints:
            frozen = json.loads(manifest_path.read_text())
            files = frozen.get('files')
            if not isinstance(files,dict) or not files:
                raise ValueError('empty recorded source fingerprint')
            for name,value in files.items():
                if not isinstance(name,str): raise ValueError('invalid source filename')
                require_hash(value,'source artifact hash')
            expected = hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
            if frozen.get('source_sha256') != expected:
                raise ValueError('corrupt frozen source fingerprint')
            fingerprints[manifest_path] = frozen
        frozen = fingerprints[manifest_path]
        if frozen['source_sha256'] != meta['source_sha256'] or frozen.get('expert_sha256') != meta['expert_sha256']:
            raise ValueError('episode/source provenance mismatch')
        if not isinstance(meta.get('window_events'),list):
            raise ValueError('missing window events')
        _validate_arrays(arrays,meta)
        episode = EvaluationEpisode(path.resolve(),meta,arrays)
        if episode.key in output:
            raise ValueError('duplicate sc2_seed within training seed')
        result = path.with_name('result.json')
        if result.exists() and json.loads(result.read_text()) != meta:
            raise ValueError('result.json differs from episode metadata')
        output[episode.key] = episode
    # One frozen K/P/model per training seed; different RL seeds may have
    # different learned weights but the same evaluator and expert.
    by_seed = {}
    for ep in output.values():
        signature = tuple(ep.metadata[k] for k in ('library','library_sha256','model_sha256','schedule_sha256',
                         'source_sha256','expert_sha256','manifest_sha256','num_latents','initial_latent_z'))
        if by_seed.setdefault(ep.key[0],signature) != signature:
            raise ValueError('mixed policy/source/panel within an evaluation arm')
    return output


def align_arms(arms):
    keys = sorted(next(iter(arms.values())))
    if not keys or any(set(rows)!=set(keys) for rows in arms.values()):
        raise ValueError('paired evaluation opening/seed sets differ')
    names = list(arms)
    for key in keys:
        reference = arms[names[0]][key].metadata
        for name in names[1:]:
            meta = arms[name][key].metadata
            for field in ('sc2_seed','training_seed','scenario_sha256','initial_state_sha256',
                          'manifest_sha256','expert_sha256','source_sha256','opening_cell'):
                if meta[field] != reference[field]:
                    raise ValueError('paired provenance differs: '+field)
    return keys


def wilson(wins,n):
    if not n: return None
    z=1.959963984540054
    p=wins/n
    mid=(p+z*z/(2*n))/(1+z*z/n)
    half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return [max(0.,mid-half),min(1.,mid+half)]


def bootstrap_ci(values,seed=0,repeats=2000):
    values=np.asarray(values,np.float64)
    if values.ndim!=1 or not np.isfinite(values).all(): raise ValueError('invalid paired differences')
    if not len(values): return None
    rng=np.random.default_rng(seed)
    means=[]
    for _ in range(repeats): means.append(float(values[rng.integers(len(values),size=len(values))].mean()))
    return np.quantile(means,[.025,.975]).tolist()


def paired_summary(before,after,seed=0,repeats=2000):
    a,b=np.asarray(before,bool),np.asarray(after,bool)
    if a.ndim!=1 or b.shape!=a.shape: raise ValueError('unaligned paired outcomes')
    n=len(a); rescued=int((~a&b).sum()); lost=int((a&~b).sum())
    delta=b.astype(float)-a.astype(float)
    return dict(n=n, baseline_wins=int(a.sum()),candidate_wins=int(b.sum()),
                baseline_win_rate=float(a.mean()) if n else None,candidate_win_rate=float(b.mean()) if n else None,
                rescued=rescued,lost=lost,net=rescued-lost,
                rate_difference=float(delta.mean()) if n else None,
                baseline_wilson95=wilson(int(a.sum()),n),candidate_wilson95=wilson(int(b.sum()),n),
                paired_difference_bootstrap95=bootstrap_ci(delta,seed,repeats),
                mcnemar_exact_p=mcnemar_exact(rescued,lost))


def first_entry(ep):
    return ep.windows[0] if ep.windows else None


def assert_common_entry(a,b):
    wa,wb=first_entry(a),first_entry(b)
    if (wa is None)!=(wb is None): raise ValueError('fixed schedule first entry differs')
    if wa is None:return
    for field in ('entry_public_sha256','entry_prefix_sha256','entry_features'):
        if wa[field] != wb[field]: raise ValueError('candidate-specific first entry: '+field)
    if event_field(wa,'entry_step') != event_field(wb,'entry_step'):
        raise ValueError('candidate-specific first entry time')


def observation_metrics(ep):
    """Local public proxies. Disappearance never proves an enemy was killed."""
    a=ep.arrays; n=len(a['alive']); alive=a['alive'].astype(bool); seen=a['enemy_mask'].astype(bool)
    kinds=a['allies'][...,:3].argmax(-1); ekinds=a['enemies'][...,:3].argmax(-1)
    active=a['option_active'].astype(bool)
    injury_mask=np.zeros(n,bool); shot_mask=np.zeros(n,bool)
    for w in ep.windows:
        start,end=event_field(w,'entry_step'),event_field(w,'end_step')
        # summary[t] observes the preceding action: include transitions from
        # option actions and the first 2/4 post-handover actions when available.
        injury_mask[start+1:min(n,end+3)]=True
        shot_mask[start+1:min(n,end+5)]=True
    previous_alive=np.concatenate((alive[:1],alive[:-1]),axis=0)
    hp_delta=a['summary'][...,1].astype(np.float64).copy()
    died=previous_alive&~alive
    previous_hp=np.concatenate((a['allies'][:1,:,5],a['allies'][:-1,:,5]),axis=0)
    # Legacy FeatureBuilder masks a dead entity's summary to zero. Its observed
    # alive->dead transition and previous public HP still establish this loss.
    hp_delta[died]=-previous_hp[died]
    hits=(hp_delta<-.15)&previous_alive
    multi=hits.sum(-1)>=2
    hydra=previous_alive & (np.concatenate((kinds[:1],kinds[:-1]),axis=0)==1)&shot_mask[:,None]
    shots=(a['summary'][...,6]>.5)&hydra
    death=died.any(-1)
    action_counts={name:0 for name in ('attack_bane','attack_other','away_move','lateral_move','toward_move','stop','unknown_move')}
    move_vectors={2:np.array([0.,1.]),3:np.array([0.,-1.]),4:np.array([1.,0.]),5:np.array([-1.,0.])}
    opportunities=0
    for t,i in zip(*np.nonzero(active[:,None]&alive)):
        opportunities+=1; action=int(a['actions'][t,i])
        if action>=6:
            e=action-6
            action_counts['attack_bane' if seen[t,e] and ekinds[t,e]==2 else 'attack_other']+=1
        elif action==1:action_counts['stop']+=1
        elif action in move_vectors:
            foes=np.flatnonzero(seen[t]&(ekinds[t]==2))
            if not len(foes):action_counts['unknown_move']+=1;continue
            e=foes[np.argmin(a['enemy_edges'][t,i,foes,2])]
            toward=a['enemy_edges'][t,i,e,:2]
            norm=float(np.linalg.norm(toward))
            if norm<1e-8:action_counts['unknown_move']+=1;continue
            cos=float(np.dot(move_vectors[action],toward)/norm)
            label='toward_move' if cos>.5 else 'away_move' if cos<-.5 else 'lateral_move'
            action_counts[label]+=1
    reasons={}; handovers=[]; deltas=[]; confirmed=exited=unknown=0
    for w in ep.windows:
        reason=event_field(w,'reason'); reasons[reason]=reasons.get(reason,0)+1
        start,end=event_field(w,'entry_step'),event_field(w,'end_step')
        if end<n:deltas.append(int(alive[end].sum()-alive[start].sum()))
        ratio=event_field(w,'handover_attackable_ratio')
        if ratio is not None:handovers.append(float(ratio))
        if reason=='bane_eliminated':
            if w.get('elimination_confirmed') is True:confirmed+=1
            else:unknown+=1
        elif reason=='bane_exited':exited+=1
    phase=None
    if not ep.won:
        prior_active=np.concatenate((np.zeros(1,bool),active[:-1]))
        if (death&prior_active).any():phase='loss_with_window_casualty'
        elif (death&shot_mask&~prior_active).any():phase='loss_with_post_handover_casualty'
        else:phase='later_or_unattributed_loss'
    injuries=[dict(step=int(t),units=np.flatnonzero(hits[t]).tolist(),
                   hp_delta=hp_delta[t].tolist()) for t in np.flatnonzero(multi&injury_mask)]
    return dict(multi_hit_game=bool((multi&injury_mask).any()),multi_hit_events=injuries,
                observed_hydra_shots=int(shots.sum()),live_hydra_transition_opportunities=int(hydra.sum()),
                action_counts=action_counts,action_opportunities=opportunities,termination_counts=reasons,
                handover_attackable_ratios=handovers,end_live_deltas=deltas,
                confirmed_bane_eliminations=confirmed,bane_distance_exits=exited,
                unconfirmed_bane_disappearances=unknown,failure_stage_proxy=phase)


def aggregate_metrics(episodes):
    rows=[observation_metrics(ep) for ep in episodes]
    windows=[w for ep in episodes for w in ep.windows]
    count=len(episodes); triggered=sum(bool(ep.windows) for ep in episodes)
    lengths=[event_field(w,'end_step')-event_field(w,'entry_step') for w in windows]
    hist={}; actions={}; phases={}; handovers=[]; live=[]
    for r in rows:
        for name,value in r['termination_counts'].items():hist[name]=hist.get(name,0)+value
        for name,value in r['action_counts'].items():actions[name]=actions.get(name,0)+value
        if r['failure_stage_proxy']:phases[r['failure_stage_proxy']]=phases.get(r['failure_stage_proxy'],0)+1
        handovers+=r['handover_attackable_ratios'];live+=r['end_live_deltas']
    denom=sum(r['action_opportunities'] for r in rows)
    hydra=sum(r['live_hydra_transition_opportunities'] for r in rows)
    shots=sum(r['observed_hydra_shots'] for r in rows)
    return dict(total_games=count,triggered_games=triggered,trigger_rate=triggered/count if count else None,
        windows=len(windows),duration=dict(mean=float(np.mean(lengths)) if lengths else None,
           median=float(np.median(lengths)) if lengths else None,p90=float(np.quantile(lengths,.9)) if lengths else None),
        entry_unit_kind_counts={str(k):sum(int((ep.arrays['alive'][event_field(w,'entry_step')] &
                (ep.arrays['allies'][event_field(w,'entry_step'),:,:3].argmax(-1)==k)).sum())
                for ep in episodes for w in ep.windows) for k in range(3)},
        multi_hit_game_rate=sum(r['multi_hit_game'] for r in rows)/triggered if triggered else None,
        hydra_shot_rate=shots/hydra if hydra else None,hydra_shots=shots,hydra_opportunities=hydra,
        action_counts=actions,action_proportions={k:v/denom if denom else None for k,v in actions.items()},
        action_opportunities=denom,termination_counts=hist,
        handover_attackable_mean=float(np.mean(handovers)) if handovers else None,
        end_live_delta_mean=float(np.mean(live)) if live else None,
        confirmed_bane_eliminations=sum(r['confirmed_bane_eliminations'] for r in rows),
        bane_distance_exits=sum(r['bane_distance_exits'] for r in rows),
        unconfirmed_bane_disappearances=sum(r['unconfirmed_bane_disappearances'] for r in rows),
        confirmed_bane_elimination_window_rate=sum(r['confirmed_bane_eliminations'] for r in rows)/len(windows) if windows else None,
        bane_distance_exit_window_rate=sum(r['bane_distance_exits'] for r in rows)/len(windows) if windows else None,
        unconfirmed_disappearance_window_rate=sum(r['unconfirmed_bane_disappearances'] for r in rows)/len(windows) if windows else None,
        failure_stage_proxies=phases)
