"""
SCHEMA.md CSV writers: 43-column 10 Hz rollout logs and 10-column trial rows.

No MuJoCo / GLFW imports. TrialTracker duck-types the simulator object.
"""

from __future__ import annotations

import csv
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .config import ROLLOUT_COLUMNS, ROLLOUT_DIR, SCHEMA_PATH, TRIAL_COLUMNS, TRIALS_CSV

class EdgeCounter:
    """Counts rising edges of named boolean conditions (optional debounce)."""

    def __init__(self):
        self.timer: Dict[str, float] = {}
        self.latched: Dict[str, bool] = {}
        self.count = 0

    def update(self, flags: Dict[str, bool], dt: float, hold_s: Dict[str, float]) -> None:
        for name, active in flags.items():
            if active:
                self.timer[name] = self.timer.get(name, 0.0) + dt
                if not self.latched.get(name, False) and self.timer[name] >= hold_s.get(name, 0.0):
                    self.latched[name] = True
                    self.count += 1
            else:
                self.timer[name] = 0.0
                self.latched[name] = False


class TrialTracker:
    """One supervisory-control trial -> one SCHEMA.md Section 4 row."""

    LIMIT_HOLD = {"wheel_current": 0.20, "hoist_current": 0.20}

    def __init__(self, sim: "VisorSim", operator_id: str):
        self.t0 = sim.time
        self.wall0 = datetime.now()
        self.operator_id = operator_id
        self.scenario = sim.scenario
        self.mode = "VISOR" if sim.visor_on else "BASELINE"
        self.delay_mode = sim.delay_mode
        self.rtt_ms = int(round(sim.fleet.latency_s * 1000.0))
        self.elapsed = 0.0
        self.idle = 0.0
        self.boundary = EdgeCounter()
        self.limits = EdgeCounter()

    def update(self, sim: "VisorSim", dt: float) -> None:
        self.elapsed += dt
        if sim.is_idle():
            self.idle += dt
        self.boundary.update(sim.boundary_flags, dt, {})
        self.limits.update(sim.limit_flags, dt, self.LIMIT_HOLD)

    def row(self) -> Dict[str, object]:
        tid = (
            f"{self.wall0.strftime('%Y%m%d-%H%M%S')}-{self.scenario}-"
            f"{self.mode.lower()}-{self.delay_mode.lower()}"
        )
        pct = 100.0 * self.idle / self.elapsed if self.elapsed > 0 else 0.0
        return {
            "trial_id": tid,
            "operator_id": self.operator_id,
            "scenario": self.scenario,
            "mode": self.mode,
            "rtt_ms": self.rtt_ms,
            "completion_time_s": f"{self.elapsed:.2f}",
            "idle_wait_pct": f"{pct:.2f}",
            "boundary_breaches": self.boundary.count,
            "limit_breaches": self.limits.count,
            "nasa_tlx": "",
        }


def append_trial_row(row: Dict[str, object], path: Path = TRIALS_CSV) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > 0:
        with path.open("r", newline="") as fh:
            header = next(csv.reader(fh), [])
        if header != TRIAL_COLUMNS:
            path = path.with_name(f"trials_{datetime.now().strftime('%Y%m%d-%H%M%S')}.csv")
            print(f"[VISOR] trials.csv header mismatch -> writing {path.name}")
    new = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=TRIAL_COLUMNS)
        if new:
            w.writeheader()
        w.writerow(row)
    return path


class RolloutRecorder:
    """10 Hz SCHEMA.md telemetry CSV writer (data/rollouts/<scenario>_<ts>.csv)."""

    def __init__(self, scenario: str):
        ROLLOUT_DIR.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.path = ROLLOUT_DIR / f"{scenario}_{ts}.csv"
        k = 1
        while self.path.exists():
            self.path = ROLLOUT_DIR / f"{scenario}_{ts}_{k}.csv"
            k += 1
        self.fh = self.path.open("w", newline="")
        self.writer = csv.writer(self.fh)
        self.writer.writerow(ROLLOUT_COLUMNS)
        self.rows = 0

    def write(self, row: Dict[str, float]) -> None:
        self.writer.writerow([_fmt(row.get(c, 0.0)) for c in ROLLOUT_COLUMNS])
        self.rows += 1
        if self.rows % 50 == 0:
            self.fh.flush()

    def close(self) -> None:
        if not self.fh.closed:
            self.fh.close()


def _fmt(v: float) -> str:
    return f"{float(v):.6g}"


def parse_schema_columns(path: Path = SCHEMA_PATH) -> Tuple[List[str], List[str]]:
    """Extract rollout (Sec 2.1-2.3) and trial (Sec 4) columns from SCHEMA.md."""
    text = path.read_text(encoding="utf-8")
    rollout: List[str] = []
    in_sec2 = False
    for line in text.splitlines():
        if line.startswith("### 2."):
            in_sec2 = True
            continue
        if line.startswith("## ") and not line.startswith("## 2."):
            in_sec2 = False
        if in_sec2 and line.startswith("| `"):
            first = line.split("|")[1]
            rollout.extend(re.findall(r"`([A-Za-z0-9_]+)`", first))
    m = re.search(r"`(trial_id(?:,[a-z_]+)+)`", text)
    trial = m.group(1).split(",") if m else []
    return rollout, trial


# Spec names used by STP analysis scripts.
RolloutLogger = RolloutRecorder
TrialLogger = TrialTracker
