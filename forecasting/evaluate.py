"""Evaluate saved checkpoints at exact lead times on their held-out runs."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .dataset import Windows, read_run
from .predictor import VISORPredictor
from .schema import HZ, LOOKBACK, SCENARIOS


def errors(pred, truth):
    """Per-channel MAE and symmetric MAPE (%). A zero/zero pair contributes 0."""
    delta = np.abs(pred - truth)
    denom = np.abs(pred) + np.abs(truth)
    ratio = np.divide(delta, denom, out=np.zeros_like(delta), where=denom > 0)
    return delta.mean(axis=0), 200 * ratio.mean(axis=0)


def evaluate(folder, device="cpu"):
    manifest = json.loads((folder / "training.json").read_text())
    model = VISORPredictor(folder / "model.pt", device=device)
    runs = [read_run(Path(path)) for path in manifest["runs"]["test"]]
    spec = model.spec
    c = len(spec.targets)
    # Keep every available test origin for each lead, including near the end
    # of the offload where a full 8-second future would exclude touchdown.
    rows = []
    leads = {10, 13, 26, 40, 50, 60, model.horizon}
    for lead in sorted(h for h in leads if h <= model.horizon):
        windows = Windows(runs, spec, lead)
        pred, truth, hold = [], [], []
        for x, y in DataLoader(windows, batch_size=64):
            pred.append(model.predict_batch(x)[:, lead - 1])
            hold.append(x[:, -1, :c].numpy())
            truth.append(y[:, -1].numpy())
        pred, truth, hold = map(np.concatenate, (pred, truth, hold))
        mae, smape = errors(pred, truth)
        hold_mae, hold_smape = errors(hold, truth)
        for j, name in enumerate(spec.targets):
            rows.append([lead / HZ, len(windows), name, mae[j], hold_mae[j],
                         smape[j], hold_smape[j]])
    with (folder / "metrics.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["lead_s", "windows", "channel", "mae", "persistence_mae",
                         "smape_pct", "persistence_smape_pct"])
        writer.writerows(rows)

    raw = runs[0].values
    horizon = min(26, model.horizon) / HZ
    model.predict(raw[:LOOKBACK], horizon)
    times = [model.predict(raw[i:i + LOOKBACK], horizon)["inference_ms"]
             for i in range(min(len(raw) - LOOKBACK, 100))]
    timing = {"device": str(model.device), "lead_s": horizon, "calls_ms": times,
              "median_ms": float(np.median(times)), "p95_ms": float(np.percentile(times, 95))}
    (folder / "runtime.json").write_text(json.dumps(timing, indent=2))
    print(f"{model.scenario} {horizon}s, median {timing['median_ms']:.2f} ms")
    for lead, count, name, mae, base, *_ in rows:
        if lead == horizon:
            print(f"  {name:16s} MAE {mae:.5g} vs persistence {base:.5g} ({count} origins)")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("runs/atgru-v2"))
    p.add_argument("--scenario", choices=[*SCENARIOS, "both"], default="both")
    p.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    args = p.parse_args()
    if args.device == "cpu":
        torch.set_num_threads(1)
    for name in SCENARIOS if args.scenario == "both" else [args.scenario]:
        evaluate(args.output / name, args.device)


if __name__ == "__main__":
    main()
