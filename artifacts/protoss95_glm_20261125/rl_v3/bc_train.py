"""Distil frozen G's legal, per-unit commands from whole development episodes."""
import argparse
from copy import deepcopy
from functools import partial
import json
from pathlib import Path

if __package__:
    from .paths import configure_runtime, output_path
else:
    from paths import configure_runtime, output_path
configure_runtime()

import numpy as np
import torch
import torch.nn.functional as F

if __package__:
    from .data import (INPUT_KEYS, ImitationData, describe_dataset, development_split, discover_shards,
                       gdemo_files, prepare_gdemo, save_checkpoint, shard_files, tensor_batch, trace_files,
                       load_checkpoint, content_hash)
    from .gdemo_data import DEFAULT_CACHE
    from .model import ActorCritic, Config
else:
    from data import (INPUT_KEYS, ImitationData, describe_dataset, development_split, discover_shards,
                      gdemo_files, prepare_gdemo, save_checkpoint, shard_files, tensor_batch, trace_files,
                      load_checkpoint, content_hash)
    from gdemo_data import DEFAULT_CACHE
    from model import ActorCritic, Config


def imitation_loss(logits, teacher, move_weight=1.):
    """Weighted mean over live decisions; validation selection still uses plain NLL."""
    nll = F.cross_entropy(logits, teacher.long(), reduction="none")
    weights = torch.where((teacher >= 2) & (teacher <= 5), move_weight, 1.)
    objective = (nll * weights).sum() / weights.sum()
    return objective, nll.mean()


def evaluate_or_train(model, loader, device, optimizer, value_coef, move_weight=1.):
    train = optimizer is not None
    model.train(train)
    units = correct = beats = joint_correct = episodes = value_beats = 0
    total_nll = total_brier = total_objective = objective_weight = 0.
    with torch.set_grad_enabled(train):
        for batch in loader:
            batch = {k: x.to(device) for k, x in batch.items()}
            result = model(batch)
            valid = batch["valid"]
            active = valid.unsqueeze(-1) & batch["alive"]
            if not active.any():
                continue
            teacher = batch["teacher_actions"]
            logits = result["logits"]
            objective, nll = imitation_loss(logits[active], teacher[active], move_weight)
            value_mask = valid & torch.isfinite(batch["win_target"])
            prediction = result["values"]
            if prediction.shape != valid.shape:
                raise ValueError("critic must return one scalar per valid beat")
            brier = ((prediction[value_mask] - batch["win_target"][value_mask]) ** 2).mean() if value_mask.any() else nll.new_zeros(())
            loss = objective + value_coef * brier
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite BC loss")
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
            matched = logits.argmax(-1) == teacher
            units += int(active.sum())
            correct += int((matched & active).sum())
            beats += int(valid.sum())
            joint_correct += int(((matched | ~active).all(-1) & valid).sum())
            episodes += valid.shape[0]
            value_beats += int(value_mask.sum())
            total_nll += float(nll.detach()) * int(active.sum())
            weight_sum = float(torch.where((teacher[active] >= 2) & (teacher[active] <= 5), move_weight, 1.).sum())
            total_objective += float(objective.detach()) * weight_sum
            objective_weight += weight_sum
            total_brier += float(brier.detach()) * int(value_mask.sum())
    if not units:
        raise ValueError("no live units in this dataset")
    return dict(episodes=episodes, beats=beats, alive_unit_beats=units, nll=total_nll/units,
                objective_nll=total_objective/objective_weight,
                alive_action_accuracy=correct/units, joint_action_accuracy=joint_correct/beats,
                value_mse=total_brier/value_beats if value_beats else None)


def main(args=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--race", choices=("protoss", "zerg"), default="protoss")
    p.add_argument("--trace-root", action="append", default=[], metavar="G_ARM_DIRECTORY",
                   help="e.g. trials/games/dev1/k_kiteafter; repeat to combine panels")
    p.add_argument("--shards", action="append", default=[], help="episode npz file or directory")
    p.add_argument("--gdemo-root", action="append", default=[], metavar="PANEL",
                   help="data_g_demo/nat or data_g_demo/hard; repeat to combine")
    p.add_argument("--cache-dir", default=str(DEFAULT_CACHE), help="persistent per-game G feature cache")
    p.add_argument("--output", required=True, help="new .pt path; exports .npz beside it")
    p.add_argument("--init-checkpoint", help="initialize weights from a BC .pt; preserves its architecture/schema")
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--validation-fraction", type=float, default=.2)
    p.add_argument("--max-episodes", type=int, help="sample this many complete episodes before splitting")
    p.add_argument("--hidden-dim", type=int, default=None, help="new model width (default 64); init checkpoint retains its width")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--device", default="cpu")
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--cosine-lr", action="store_true", help="decay the learning rate to zero over the requested epochs")
    p.add_argument("--move-weight", type=float, default=1., help="positive loss weight for teacher actions N/S/E/W")
    p.add_argument("--value-coef", type=float, default=0.,
                   help="optional outcome regression on G demonstration episodes")
    cfg = p.parse_args(args)
    if cfg.race=="zerg" and (cfg.trace_root or cfg.gdemo_root):
        p.error("Zerg training uses Zerg --shards, not Protoss demonstrations")
    output = output_path(cfg.output)
    best_output = output.with_name("model_best.pt")
    if output == best_output:
        p.error("--output must differ from the extra model_best.pt snapshot")
    for dest in (output, output.with_suffix(".npz"), best_output, best_output.with_suffix(".npz")):
        if dest.exists():
            raise FileExistsError(dest)
    cache = output_path(cfg.cache_dir)
    if (cfg.epochs < 1 or cfg.batch_size < 1 or cfg.lr <= 0 or cfg.workers < 0 or cfg.value_coef < 0
            or not np.isfinite([cfg.lr, cfg.move_weight, cfg.value_coef]).all() or cfg.move_weight <= 0):
        p.error("invalid training hyperparameters")
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    episodes = trace_files(cfg.trace_root) + shard_files(discover_shards(cfg.shards), cfg.race) + gdemo_files(cfg.gdemo_root, cache)
    if len({(ep.path, ep.seed) for ep in episodes}) != len(episodes):
        p.error("duplicate source")
    if cfg.max_episodes is not None:
        if cfg.max_episodes < 2:
            p.error("--max-episodes must allow both train and validation games")
        episodes = [episodes[i] for i in rng.permutation(len(episodes))[:cfg.max_episodes]]
    train_eps, val_eps = development_split(episodes, cfg.validation_fraction, cfg.seed)
    prepare_gdemo(episodes, INPUT_KEYS)
    # Each batch contains complete sequences; no windows from validation enter fitting.
    common = dict(batch_size=cfg.batch_size, num_workers=cfg.workers,
                  timeout=60 if cfg.workers else 0,
                  collate_fn=partial(tensor_batch, device="cpu"))
    train_loader = torch.utils.data.DataLoader(ImitationData(train_eps), shuffle=True,
                                               generator=torch.Generator().manual_seed(cfg.seed), **common)
    val_loader = torch.utils.data.DataLoader(ImitationData(val_eps), shuffle=False, **common)
    parent_sha = None
    if cfg.init_checkpoint:
        model, _ = load_checkpoint(cfg.init_checkpoint, cfg.device)
        parent_sha = content_hash(cfg.init_checkpoint)
        if getattr(model.config,"race","protoss") != cfg.race:
            p.error("checkpoint race mismatch")
        if cfg.hidden_dim is not None and cfg.hidden_dim != model.config.hidden_dim:
            p.error("--hidden-dim conflicts with --init-checkpoint architecture")
    else:
        model = ActorCritic(Config(hidden_dim=64 if cfg.hidden_dim is None else cfg.hidden_dim, race=cfg.race)).to(cfg.device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs) if cfg.cosine_lr else None
    history = []
    best_key, best_state, best_optimizer, best_epoch = None, None, None, None
    for epoch in range(1, cfg.epochs + 1):
        lr = opt.param_groups[0]["lr"]
        fit = evaluate_or_train(model, train_loader, cfg.device, opt, cfg.value_coef, cfg.move_weight)
        check = evaluate_or_train(model, val_loader, cfg.device, None, cfg.value_coef, cfg.move_weight)
        row = {"epoch": epoch, "lr": lr, "train": fit, "validation": check}
        history.append(row)
        print(json.dumps(row), flush=True)
        key = (check["nll"], -check["joint_action_accuracy"])
        if best_key is None or key < best_key:
            best_key, best_epoch = key, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_optimizer = deepcopy(opt.state_dict())
        if scheduler is not None:
            scheduler.step()
    meta = dict(method="bc", options=vars(cfg), train=describe_dataset(train_eps),
                validation=describe_dataset(val_eps), history=history,
                parent_checkpoint_sha256=parent_sha, model_schema=model.config.schema_version,
                optimizer_restored=False, best_epoch=best_epoch,
                best_selection="minimum validation nll; maximum joint_action_accuracy breaks ties",
                best_checkpoint=str(best_output))
    save_checkpoint(model, output, meta, opt)
    model.load_state_dict(best_state)
    opt.load_state_dict(best_optimizer)
    save_checkpoint(model, best_output, dict(meta, snapshot="best", selected_epoch=best_epoch), opt)
    return meta


if __name__ == "__main__":
    main()
