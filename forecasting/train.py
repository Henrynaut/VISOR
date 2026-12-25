"""Train one checkpoint per scenario. Run with python -m forecasting.train."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .config import TrainConfig
from .dataset import Windows, fit_scaler, split_runs
from .model import AttentionGRU
from .schema import COLUMNS, HZ, SCENARIOS, steps


def fit(scenario, root, output, cfg, horizon, device):
    torch.manual_seed(cfg.seed)
    spec = SCENARIOS[scenario]
    splits, duplicates = split_runs(root, scenario, horizon)
    sets = {k: Windows(runs, spec, horizon, filter_idle=k == "train", include_tail=True)
            for k, runs in splits.items()}
    loaders = {k: DataLoader(ds, cfg.batch_size, shuffle=k == "train")
               for k, ds in sets.items()}
    report = {
        "scenario": scenario, "config": asdict(cfg), "steps": horizon,
        "device": str(device), "torch": str(torch.__version__),
        "runs": {k: [str(r.path) for r in runs] for k, runs in splits.items()},
        "duplicates": duplicates, "windows": {k: len(ds) for k, ds in sets.items()},
        "history": [],
    }
    print(scenario, report["windows"], f"duplicates excluded: {len(duplicates)}", flush=True)
    mean, std = (v.to(device) for v in fit_scaler(splits["train"], spec))
    c = len(spec.targets)
    bounds = torch.tensor([0.0 if k in ("motor_current", "hoist_current", "hoist_tension")
                           else -torch.inf for k in spec.targets], device=device)
    lower = (bounds - mean[:c]) / std[:c]
    model = AttentionGRU(c, len(spec.covariates), cfg.hidden, horizon, lower).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    best_loss = float("inf")
    best_epoch = 0
    for epoch in range(1, cfg.epochs + 1):
        losses = {}
        for phase in ("train", "validation"):
            training = phase == "train"
            model.train(training)
            total = 0.0
            with torch.set_grad_enabled(training):
                for x, y in loaders[phase]:
                    pred = model((x.to(device) - mean) / std)
                    goal = (y.to(device) - mean[:c]) / std[:c]
                    # Ignore padding only. Real nonfinite samples fail validation at load.
                    valid = ~goal.isnan()
                    squared = (pred - goal.nan_to_num()).square() * valid
                    loss = (squared.sum((1, 2)) / valid.sum((1, 2))).mean()
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"{scenario} nonfinite loss in {phase}")
                    if training:
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        optimizer.step()
                    total += loss.item() * len(x)
            losses[phase] = total / len(sets[phase])
        report["history"].append({"epoch": epoch, **losses})
        if epoch == 1 or epoch % 10 == 0:
            print(f"{scenario} epoch {epoch}: standardized MSE {losses}", flush=True)
        if losses["validation"] < best_loss:
            best_loss = losses["validation"]
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if epoch - best_epoch >= cfg.patience:
            break

    model.load_state_dict(best_state)
    model.eval()
    # Signed validation errors in physical units, kept as whole trajectories.
    errors = []
    with torch.inference_mode():
        for x, y in loaders["validation"]:
            pred = model((x.to(device) - mean) / std) * std[:c] + mean[:c]
            errors.append(y - pred.cpu())
    residuals = torch.cat(errors)
    if len(residuals) > 512:
        residuals = residuals[torch.linspace(0, len(residuals)-1, 512).long()]
    checkpoint = {
        "version": 2, "scenario": scenario, "columns": COLUMNS, "features": spec.features,
        "targets": spec.targets, "hidden": cfg.hidden, "horizon": horizon,
        "state": best_state, "mean": mean.cpu(), "std": std.cpu(), "residuals": residuals,
    }
    report.update(best_epoch=best_epoch, best_validation_mse=best_loss)
    output.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, output / "model.pt")
    (output / "training.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(f"{scenario}: selected epoch {best_epoch}, saved {output / 'model.pt'}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data/rollouts"))
    p.add_argument("--output", type=Path, default=Path("runs/atgru-v2"))
    p.add_argument("--scenario", choices=[*SCENARIOS, "both"], default="both")
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"])
    p.add_argument("--horizon-s", type=float, default=8.0)
    p.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    p.add_argument("--seed", type=int, default=TrainConfig.seed)
    args = p.parse_args()
    if args.epochs < 1:
        p.error("epochs must be positive")
    horizon = steps(args.horizon_s)
    if args.horizon_s != horizon / HZ:
        p.error("training horizons must be multiples of 0.1 seconds")
    if args.device == "cpu":
        torch.set_num_threads(1)
    cfg = TrainConfig(epochs=args.epochs, seed=args.seed)
    for name in SCENARIOS if args.scenario == "both" else [args.scenario]:
        fit(name, args.data, args.output / name, cfg, horizon, args.device)


if __name__ == "__main__":
    main()
