# VISOR At-GRU baseline

Run from the repository root with Python 3.11. The forecasting path only needs
NumPy and PyTorch. On a CUDA node install the appropriate PyTorch build first.

```sh
python -m pip install -r forecasting/requirements.txt
python -m forecasting.train --scenario both --output runs/atgru-v2
python -m forecasting.evaluate --scenario both --output runs/atgru-v2
python -m unittest discover -s tests -p 'test_forecasting.py' -v
```

Training uses one CPU thread by default. Both commands accept `--device cuda`
or `--device mps` and `--scenario trailer` or `--scenario crane`. Training
also supports `--epochs`, `--seed`, `--data` and `--horizon-s` (1–8, default 8).
Use a fresh output directory to preserve previous results.

## Data and evaluation

The loader searches `data/rollouts/` recursively for `trailer_*.csv` and
`crane_*.csv` with all 43 [schema](../SCHEMA.md) columns in order at 10 Hz.
Keep a single run per file. It sorts by filename, discards identical signal
sequences even if timestamps or RTT labels differ, then reserves the last
two unique runs for validation and testing respectively. Check the exact
membership in `training.json` before interpreting any scores. Similar runs
from the same scripted maneuver can still overlap in behavior.

Each input contains the last 50 samples. No future command, absolute timestamp
or RTT label is fed into the model. The next sample is +0.1 s. Only training
runs determine normalization. Training skips near-static histories using
scenario-specific motion. At the end of a run, windows with at least one
second remaining still supervise the available forecast steps. The loss
averages standardized squared error over valid elements per window.

Each target has an independent sequence of its own past values plus common
measured covariates. The GRU and temporal attention share weights across
streams. Each target has its own direct multi-step output head that predicts
changes from the last reading. Current magnitudes and tension have a zero
floor. There are no PINN loss terms in this baseline.

- Trailer inputs include controls, tracking error, IMU, slope, slip and torque.
  Outputs include rover pose and velocity, trailer pose, hitch angle, drive
  current and temperature.
- Crane inputs include boom angles and cable length. Outputs include payload
  position, sway, sway rates, tension, hoist current and temperature.
  The stationary carrier keeps its last measured pose.

Each scenario directory contains `model.pt`, `training.json`, `metrics.csv`
and `runtime.json`. Validation loss selects the checkpoint. Evaluation uses
every valid origin for each lead independently. MAE uses the original units
(including radians). sMAPE uses 200 × absolute error divided by the sum of
absolute magnitudes, with two zeros scored as zero. Near-zero targets can
give high sMAPE even with small MAE. Persistence holds the last observation
constant. Overlapping windows are correlated. Timing covers warmed single-window
calls, including preprocessing, copying back to CPU and postprocessing.

## Offline inference

```python
from forecasting import VISORPredictor

model = VISORPredictor("runs/atgru-v2/trailer/model.pt", device="cpu")
out = model.predict(telemetry_window, horizon_s=2.6)
print(model.spec.aux)  # pred_aux column order
```

Supply a numeric (50, 43) array in CSV order from the matching scenario.
The 26-column live simulator buffer still needs an adapter that retains the
additional measurements. Launching the visualizer alone will use its analytical
fallback. Each output row is a 0.1 s step, ending at the nearest sampled lead.

The radius is the 90th percentile validation distance error at each lead
(rover XYZ for trailer, payload XYZ for crane). The breach estimate adds
complete validation error sequences to the forecast and counts the fraction
exceeding the modeled drive or hoist limits (current above 9.42 A for two
consecutive samples, temperature above 85 °C, or crane tension above 120 N).
These exploratory estimates share the checkpoint selection data. They need
independent calibration before use for alerts.

The initial runs are scripted PREVIEW demos. The 2.6 s metric measures
forecast lead time only. Reserve new maneuvers for final comparisons against
the analytical models and for delayed-operation experiments.
