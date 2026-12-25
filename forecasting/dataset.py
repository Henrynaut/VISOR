"""Load the locked rollout format. No simulator imports or future covariates."""

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .schema import COLUMNS, HZ, LOOKBACK, indices


@dataclass
class Run:
    path: Path
    values: np.ndarray


def validate(values):
    if values.ndim != 2 or values.shape[1] != len(COLUMNS):
        raise ValueError(f"Expected {len(COLUMNS)} columns in SCHEMA.md order")
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite telemetry")
    if not np.allclose(np.diff(values[:, 0]), 1 / HZ, rtol=0, atol=1e-4):
        raise ValueError("Expected consecutive 10 Hz timestamps")


def read_run(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        if tuple(next(csv.reader(stream), [])) != COLUMNS:
            raise ValueError(f"{path}: unexpected header or channel order")
        values = np.loadtxt(stream, delimiter=",", ndmin=2)
    try:
        validate(values)
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from error
    return Run(path, values)


def split_runs(root, scenario, horizon):
    """Sort by filename, reserve the last two unique runs for validation and test."""
    paths = sorted(Path(root).rglob(f"{scenario}_*.csv"), key=lambda p: (p.name, str(p)))
    runs, duplicates = [], {}
    for path in paths:
        run = read_run(path)
        if len(run.values) < LOOKBACK + horizon:
            raise ValueError(f"{path}: too short for the requested horizon")
        # Compare recorded signals, ignoring timestamp origins and RTT labels.
        match = next((r for r in runs if np.array_equal(r.values[:, 2:], run.values[:, 2:])), None)
        if match is None:
            runs.append(run)
        else:
            duplicates[str(path)] = str(match.path)
    if len(runs) < 3:
        raise ValueError(f"{scenario}: need at least 3 distinct runs, found {len(runs)}")
    return {"train": runs[:-2], "validation": runs[-2:-1], "test": runs[-1:]}, duplicates


def fit_scaler(train_runs, spec):
    values = np.concatenate([r.values[:, indices(spec.features)] for r in train_runs])
    # Keep almost-constant signals (e.g. level terrain) from amplifying roundoff.
    scale = values.std(axis=0)
    scale[scale < 1e-5] = 1.0
    return torch.tensor(values.mean(axis=0), dtype=torch.float32), torch.tensor(
        scale, dtype=torch.float32)


class Windows(Dataset):
    """First forecast step follows the final input by 0.1 s. Never cross a file boundary."""

    def __init__(self, runs, spec, horizon, *, filter_idle=False, include_tail=False):
        self.data = []
        self.starts = []
        self.horizon = horizon
        self.channels = len(spec.targets)
        for i, run in enumerate(runs):
            values = run.values
            self.data.append(torch.tensor(values[:, indices(spec.features)], dtype=torch.float32))
            activity = values[:, indices(spec.activity)]
            # Near touchdown/release, shorter futures are still useful supervision.
            min_future = HZ if include_tail else horizon
            for t in range(LOOKBACK, len(values) - min_future + 1):
                if filter_idle and np.ptp(activity[t - LOOKBACK:t], axis=0).max() < 1e-4:
                    continue
                self.starts.append((i, t))
        if not self.starts:
            raise ValueError("No usable windows for this split")

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, index):
        i, t = self.starts[index]
        series = self.data[i]
        target = series[t:t + self.horizon, :self.channels]
        if len(target) < self.horizon:
            target = torch.nn.functional.pad(target, (0, 0, 0, self.horizon - len(target)),
                                             value=float("nan"))
        return series[t - LOOKBACK:t], target
