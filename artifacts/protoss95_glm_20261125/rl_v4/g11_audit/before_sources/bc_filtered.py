"""Outcome/cell-weighted BC on complete, legal expert demonstrations.

This is an experimental data-selection baseline, not evidence that losing games
are bad demonstrations. Split all openings before filtering; validation always
keeps its original outcome/cell distribution. K=0 exports retain Schema-3 ABI.
"""
import argparse
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
import json
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rl_v4.paths import HERE, configure_runtime, output_path
configure_runtime()

import numpy as np
import torch
import torch.nn.functional as F

from rl_v4.data import (content_hash, describe_dataset, development_split,
                       discover_shards, read_inputs, shard_files, tensor_batch,
                       validate_actions)
from rl_v4.model import ActorCritic, Config, load_checkpoint, save_checkpoint

OUTCOMES = ('win', 'loss', 'draw', 'timeout')


def cell_names(race):
    special = 'colossus' if race == 'protoss' else 'baneling'
    return {f'{layout}|{presence}_{special}' for layout in ('compact', 'spread')
            for presence in ('has', 'no')}


def public_initial_cell(frame, race):
    """Cell from first pre-action own roster/positions only; no outcome fields.

    'spread' means maximum friendly centre distance >6 game units, matching the
    frozen G-demo `dispersed` definition. Special=Colossus (Protoss) / Baneling
    (Zerg), the third public type channel. The caller must supply episode start.
    """
    if race not in ('protoss', 'zerg'):
        raise ValueError('unsupported race')
    own = np.asarray(frame['allies'], np.float64)
    alive = np.asarray(frame['alive'], bool)
    context = np.asarray(frame['global'], np.float64)
    if (own.shape != (5, 9) or alive.shape != (5,) or context.shape != (9,)
            or not alive.all() or not np.isfinite(own).all()
            or not np.isfinite(context).all() or abs(context[0]) > 1e-7):
        raise ValueError('cell weighting requires the first public 5-unit opening frame')
    types = own[:, :3]
    if not np.isin(types, (0.,1.)).all() or not np.all(types.sum(-1) == 1.):
        raise ValueError('invalid public roster type encoding')
    positions = own[:, 3:5]*32.
    distance = np.linalg.norm(positions[:, None]-positions[None, :], axis=-1)
    layout = 'spread' if float(distance.max()) > 6. else 'compact'
    special = 'colossus' if race == 'protoss' else 'baneling'
    return f'{layout}|{"has" if types[:, 2].any() else "no"}_{special}'


def load_cell_weights(path, race):
    """Read {version:1,race,default:1,cells:{'spread|has_colossus':2,...}}.

    Values multiply training loss, not validation or outcome targets. Unknown
    cell keys are rejected so a misspelled condition cannot silently do nothing.
    """
    if path is None:
        return dict(version=1, race=race, default=1., cells={})
    def unique(pairs):
        record = {}
        for key, value in pairs:
            if key in record:
                raise ValueError('duplicate cell JSON key: '+str(key))
            record[key] = value
        return record
    cfg = json.loads(Path(path).read_text(), object_pairs_hook=unique)
    if (not isinstance(cfg, dict) or set(cfg)-{'version','race','default','cells'}
            or cfg.get('version') != 1 or cfg.get('race') != race
            or not isinstance(cfg.get('cells'), dict)
            or set(cfg['cells'])-cell_names(race)):
        raise ValueError('invalid public opening cell-weight schema')
    cfg.setdefault('default', 1.)
    for value in [cfg['default'], *cfg['cells'].values()]:
        if type(value) not in (int, float) or not np.isfinite(value) or value < 0:
            raise ValueError('cell weights must be finite and nonnegative')
    return cfg


@dataclass(frozen=True)
class WeightedEpisode:
    source: object
    outcome: str
    cell: str
    weight: float


def _is_gdemo(source):
    return hasattr(source, 'subset') and hasattr(source, 'cache')


def _gdemo_metadata(source):
    with np.load(source.path, allow_pickle=False) as data:
        indices = np.flatnonzero(data['seed'] == int(source.seed))
        if len(indices) != 1:
            raise ValueError('missing or ambiguous G-demo game')
        i = int(indices[0])
        roster = np.asarray(data['roster'][i])
        positions = np.asarray(data['spawn_ally'][i], np.float64)
        if roster.shape != (3,) or positions.shape != (5,2) or not np.isfinite(positions).all():
            raise ValueError('invalid G-demo public opening')
        spread = float(np.linalg.norm(positions[:,None]-positions[None,:],axis=-1).max()) > 6.
        if bool(data['dispersed'][i]) != spread:
            raise ValueError('G-demo dispersed flag disagrees with public opening')
        cell = f'{"spread" if spread else "compact"}|{"has" if roster[2]>0 else "no"}_colossus'
        return str(data['outcome'][i]), cell


def source_metadata(source, race):
    """Inspect only outcome and first public frame, after source admission."""
    if content_hash(source.path) != source.digest:
        raise ValueError('demonstration source changed after indexing')
    if _is_gdemo(source):
        if race != 'protoss':
            raise ValueError('G-demo is Protoss-only')
        outcome, cell = _gdemo_metadata(source)
    else:
        with np.load(source.path, allow_pickle=False) as data:
            meta = json.loads(str(data['metadata_json'].item()))
            outcome = meta.get('outcome')
            frame = {key: data[key][0] for key in ('allies','alive','global')}
            cell = public_initial_cell(frame, race)
    if outcome not in OUTCOMES:
        raise ValueError('demonstration lacks an unambiguous terminal outcome')
    return outcome, cell


def select_training(items, race, wins_only=False, loss_weight=1., cell_weights=None):
    if not np.isfinite(loss_weight) or loss_weight < 0:
        raise ValueError('loss weight must be finite and nonnegative')
    config = cell_weights or load_cell_weights(None, race)
    selected, rows = [], []
    for source in items:
        outcome, cell = source_metadata(source, race)
        weight = 1. if outcome == 'win' else (0. if wins_only else float(loss_weight))
        weight *= float(config['cells'].get(cell, config['default']))
        if not np.isfinite(weight) or weight > np.finfo(np.float32).max:
            raise ValueError('combined episode weight is outside finite float32 range')
        rows.append(dict(path=str(source.path), seed=source.seed, outcome=outcome, cell=cell,
                         training_weight=weight))
        if weight > 0:
            selected.append(WeightedEpisode(source, outcome, cell, weight))
    if not selected:
        raise ValueError('outcome/cell filtering left no positive-weight training episodes')
    return selected, rows


def load_demonstration(item, race, control_mask_only=False):
    source = item.source
    if content_hash(source.path) != source.digest:
        raise ValueError('demonstration source changed after indexing')
    if _is_gdemo(source):
        if control_mask_only:
            raise ValueError('G-demo has no option window mask; use complete window_bc_collect shards')
        from rl_v3.gdemo_data import cached_game
        from rl_v3.data import INPUT_KEYS as LEGACY_KEYS
        data = cached_game(source, LEGACY_KEYS)
        episode = read_inputs(data, race)
        teacher = np.asarray(data['teacher_actions'])
        if not np.all(np.asarray(data['win_target']) == float(item.outcome == 'win')):
            raise ValueError('G-demo cache outcome disagrees with source')
    else:
        with np.load(source.path, allow_pickle=False) as data:
            episode = read_inputs(data, race)
            teacher, executed = data['base_action'], data['actions']
            control = np.asarray(data['control_mask'])
            meta = json.loads(str(data['metadata_json'].item()))
            if (teacher.dtype.kind not in 'iu' or executed.dtype.kind not in 'iu'
                    or not np.array_equal(teacher, executed) or control.dtype != bool
                    or control.shape != teacher.shape
                    or (control.any() and not (control_mask_only and meta.get('collection_mode')=='window_bc_collect'))):
                raise ValueError('filtered BC requires pure executed expert commands equal to base_action')
            if control_mask_only:
                scope = np.asarray(data['window_mask'] if 'window_mask' in data else control)
                if scope.dtype != bool or scope.shape != teacher.shape or np.any(scope & ~episode['alive']):
                    raise ValueError('invalid BC window/control scope')
                episode['bc_control_mask'] = scope.copy()
            terminated, truncated = np.asarray(data['terminated'], bool), np.asarray(data['truncated'], bool)
            n = len(episode['valid'])
            if (terminated.shape != (n,) or truncated.shape != (n,) or n == 0
                    or terminated[:-1].any() or not terminated[-1] or truncated.any()):
                raise ValueError('BC filtering requires complete terminal expert episodes')
    episode['teacher_actions'] = np.asarray(teacher, np.int64)
    validate_actions(episode, 'teacher_actions')
    episode['latent_z'] = np.full(len(episode['valid']), -1, np.int64)
    episode['sample_weight'] = np.full(len(episode['valid']), item.weight, np.float32)
    episode['win_target'] = np.full(len(episode['valid']), float(item.outcome == 'win'), np.float32)
    return episode


class FilteredData(torch.utils.data.Dataset):
    def __init__(self, items, race, control_mask_only=False):
        self.items, self.race, self.control_mask_only = list(items), race, control_mask_only

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return load_demonstration(self.items[index], self.race, self.control_mask_only)


def weighted_imitation_loss(logits, teacher, active, episode_weights, move_weight=1., normalizer=None):
    """Weighted live-decision NLL with an optional frozen dataset normalizer.

    Training passes mean selected-episode weight as a fixed denominator. This
    prevents an episode's weight cancelling itself when batch_size=1. Without a
    normalizer, this helper computes the conventional weighted-mean diagnostic.
    """
    nll = F.cross_entropy(logits[active], teacher[active].long(), reduction='none')
    weights = episode_weights[..., None].expand_as(active)[active].to(nll.dtype)
    weights *= torch.where((teacher[active]>=2)&(teacher[active]<=5), move_weight, 1.).to(nll.dtype)
    if not len(nll) or not torch.isfinite(weights).all() or weights.sum() <= 0:
        raise ValueError('minibatch has no positive-weight live decisions')
    denominator = weights.sum() if normalizer is None else nll.new_tensor(len(nll)*normalizer)
    if not torch.isfinite(denominator) or denominator <= 0:
        raise ValueError('invalid frozen dataset weight normalizer')
    return (nll*weights).sum()/denominator, nll.mean(), float(denominator.detach())


def run_epoch(model, dataset, indices, batch_size, device, optimizer=None, value_coef=0., move_weight=1.):
    training = optimizer is not None
    model.train(training)
    normalizer = float(np.mean([item.weight for item in dataset.items])) if training else 1.
    counts = dict(episodes=0, alive_unit_beats=0, beats=0, action_beats=0, correct=0, joint=0)
    total_nll = weighted_nll = weighted_units = value_sum = 0.
    with torch.set_grad_enabled(training):
        for start in range(0, len(indices), batch_size):
            batch = tensor_batch([dataset[i] for i in indices[start:start+batch_size]], device)
            out = model(batch)
            active = batch['alive'].bool() & batch['valid'][...,None]
            if 'bc_control_mask' in batch:
                active = active & batch['bc_control_mask'].bool()
            if active.any():
                objective, nll, weight = weighted_imitation_loss(out['logits'], batch['teacher_actions'], active,
                        batch['sample_weight'], move_weight if training else 1., normalizer=normalizer)
            else:
                objective = nll = out['logits'].sum()*0.
                weight = 0.
            valid = batch['valid']
            square = (out['values'][valid]-batch['win_target'][valid].to(out['values'].dtype)).square()
            value_weights = batch['sample_weight'][valid]
            mse = (square*value_weights).sum()/(len(square)*normalizer)
            loss = objective+value_coef*mse
            if not torch.isfinite(loss):
                raise FloatingPointError('nonfinite filtered BC objective')
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
            matched = out['logits'].argmax(-1) == batch['teacher_actions']
            counts['episodes'] += len(batch['valid'])
            counts['alive_unit_beats'] += int(active.sum())
            counts['beats'] += int(valid.sum())
            counts['action_beats'] += int((valid & active.any(-1)).sum())
            counts['correct'] += int((matched & active).sum())
            counts['joint'] += int(((matched | ~active).all(-1) & valid & active.any(-1)).sum())
            total_nll += float(nll.detach())*int(active.sum())
            weighted_nll += float(objective.detach())*weight
            weighted_units += weight
            value_sum += float(square.detach().sum())
    if not counts['alive_unit_beats']:
        raise ValueError('no live training/validation opportunities')
    return dict(episodes=counts['episodes'], beats=counts['beats'], alive_unit_beats=counts['alive_unit_beats'],
                nll=total_nll/counts['alive_unit_beats'], objective_nll=weighted_nll/weighted_units,
                alive_action_accuracy=counts['correct']/counts['alive_unit_beats'],
                joint_action_accuracy=counts['joint']/counts['action_beats'], value_mse=value_sum/counts['beats'])


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--race', choices=('protoss','zerg'), default='protoss')
    p.add_argument('--shards', action='append', default=[], help='Complete pure expert NPZs or directories')
    p.add_argument('--gdemo-root', action='append', default=[], help='Protoss data_g_demo/nat or hard')
    p.add_argument('--cache-dir', default=str(HERE/'runs/bc_filtered_cache'))
    choices = p.add_mutually_exclusive_group()
    choices.add_argument('--wins-only', action='store_true')
    choices.add_argument('--loss-weight', type=float, default=1.)
    p.add_argument('--cell-weight-json')
    p.add_argument('--control-mask-only', action='store_true',
                   help='Full recurrent warm-up; BC action loss only on recorded window/control slots')
    p.add_argument('--init-checkpoint')
    p.add_argument('--hidden-dim', type=int, default=None)
    p.add_argument('--epochs', type=int, default=3)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--move-weight', type=float, default=1.)
    p.add_argument('--value-coef', type=float, default=0.)
    p.add_argument('--validation-fraction', type=float, default=.2)
    p.add_argument('--max-episodes', type=int)
    p.add_argument('--seed', type=int, default=17)
    p.add_argument('--device', default='cpu')
    p.add_argument('--output', required=True)
    p.add_argument('--dry-run', action='store_true')
    return p


def main(args=None):
    p = parser()
    cfg = p.parse_args(args)
    if (cfg.epochs < 1 or cfg.batch_size < 1 or not 0 < cfg.validation_fraction < 1
            or not np.isfinite([cfg.lr,cfg.loss_weight,cfg.move_weight,cfg.value_coef]).all()
            or cfg.lr <= 0 or cfg.loss_weight < 0 or cfg.move_weight <= 0 or cfg.value_coef < 0
            or (cfg.max_episodes is not None and cfg.max_episodes < 2)):
        p.error('invalid BC training or selection parameters')
    if cfg.hidden_dim is not None and (cfg.hidden_dim < 4 or cfg.hidden_dim % 4):
        p.error('--hidden-dim must be positive and divisible by four')
    if cfg.race == 'zerg' and cfg.gdemo_root:
        p.error('G demonstrations are Protoss-only; use Zerg --shards')
    if cfg.control_mask_only and cfg.gdemo_root:
        p.error('--control-mask-only requires window/control annotated shards, not G-demo')
    if not cfg.shards and not cfg.gdemo_root:
        p.error('provide --shards or --gdemo-root')
    destination = output_path(cfg.output)
    if destination.suffix != '.pt':
        p.error('--output must end in .pt')
    if not cfg.dry_run and (destination.exists() or destination.with_suffix('.npz').exists()):
        raise FileExistsError('BC outputs are immutable')
    cache = output_path(cfg.cache_dir)
    weights = load_cell_weights(cfg.cell_weight_json, cfg.race)
    sources = shard_files(discover_shards(cfg.shards), cfg.race)
    if cfg.gdemo_root:
        from rl_v3.gdemo_data import gdemo_files
        sources += gdemo_files(cfg.gdemo_root, cache)
    if len({(str(ep.path), ep.seed) for ep in sources}) != len(sources):
        raise ValueError('duplicate demonstration source')
    rng = np.random.default_rng(cfg.seed)
    if cfg.max_episodes:
        sources = [sources[i] for i in rng.permutation(len(sources))[:cfg.max_episodes]]
    # Crucially, split BEFORE outcome selection or cell reweighting.
    train_sources, val_sources = development_split(sources, cfg.validation_fraction, cfg.seed)
    train, selected_rows = select_training(train_sources, cfg.race, cfg.wins_only, cfg.loss_weight, weights)
    validation = [WeightedEpisode(ep, *source_metadata(ep, cfg.race), 1.) for ep in val_sources]
    report = dict(method='bc_filtered', race=cfg.race, options=vars(cfg),
                  sources=describe_dataset(sources), train_before_filter=describe_dataset(train_sources),
                  validation=describe_dataset(val_sources), train_after_filter=len(train),
                  selected_training_sources=selected_rows,
                  validation_sources=[dict(path=str(x.source.path),seed=x.source.seed,outcome=x.outcome,cell=x.cell) for x in validation],
                  train_outcomes=dict(Counter(x.outcome for x in train)),
                  validation_outcomes=dict(Counter(x.outcome for x in validation)),
                  cell_weights=weights, cell_weight_sha256=content_hash(cfg.cell_weight_json) if cfg.cell_weight_json else None,
                  protocol='split_all_openings_before_filter; unfiltered_unweighted_validation',
                  objective='weighted_live_unit_decision_NLL / fixed_training_mean_episode_weight',
                  validation_selection='plain_NLL_then_joint_accuracy',
                  sc2_games=0)
    model = None
    if cfg.init_checkpoint:
        # Dry runs validate actual source compatibility without initializing CUDA.
        model, _ = load_checkpoint(cfg.init_checkpoint, 'cpu')
        if model.config.race != cfg.race or model.config.num_latents != 0:
            raise ValueError('filtered BC requires a matching-race K=0 Schema-3 initialization')
        if cfg.hidden_dim is not None and cfg.hidden_dim != model.config.hidden_dim:
            raise ValueError('hidden-dim conflicts with initialization checkpoint')
        report['parent_checkpoint_sha256'] = content_hash(cfg.init_checkpoint)
    if cfg.dry_run:
        report.update(dry_run=True, optimizer_steps=0)
        print(json.dumps(report, sort_keys=True), flush=True)
        return report
    torch.manual_seed(cfg.seed)
    if model is not None:
        model = model.to(cfg.device)
    else:
        model = ActorCritic(Config(race=cfg.race, hidden_dim=cfg.hidden_dim or 64)).to(cfg.device)
    # Only selected training and all validation demos need feature caches.
    if cfg.gdemo_root:
        from rl_v3.gdemo_data import prepare_gdemo
        from rl_v3.data import INPUT_KEYS as LEGACY_KEYS
        prepare_gdemo([x.source for x in train+validation], LEGACY_KEYS)
    train_set = FilteredData(train,cfg.race,cfg.control_mask_only)
    val_set = FilteredData(validation,cfg.race,cfg.control_mask_only)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    best, best_state, best_optimizer, history = None, None, None, []
    for epoch in range(1,cfg.epochs+1):
        fit = run_epoch(model, train_set, rng.permutation(len(train_set)), cfg.batch_size,
                        cfg.device, optimizer, cfg.value_coef, cfg.move_weight)
        check = run_epoch(model, val_set, list(range(len(val_set))), cfg.batch_size,
                          cfg.device, None, cfg.value_coef)
        row = dict(epoch=epoch, train=fit, validation=check)
        history.append(row)
        print(json.dumps(row), flush=True)
        key = (check['nll'],-check['joint_action_accuracy'])
        if best is None or key < best:
            best = key
            report['best_epoch'] = epoch
            best_state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            best_optimizer = deepcopy(optimizer.state_dict())
    model.load_state_dict(best_state)
    optimizer.load_state_dict(best_optimizer)
    report.update(history=history, snapshot='best_unfiltered_validation')
    save_checkpoint(model, destination, report, optimizer)
    destination.with_suffix('.bc_report.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
    return report


if __name__ == '__main__':
    main()
