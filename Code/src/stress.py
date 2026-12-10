"""Paired stress study on fresh synthetic cohorts using the frozen operating points.

Each replicate contains 60 twelve-hour patients. Half receive one rectangular
event. Reusing a patient's baseline, shifts, noise and dropout draws across
conditions isolates one stressor at a time. The main generator and held-out
labels are independent of this supplemental experiment.
"""
import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from agent import CHANNELS, CONFIG, ROOT, features, infer
from evaluate import measure, summarize
from generate_data import MINUTES


SEED_BASES = (9106000, 9116000, 9126000)
PATIENTS_PER_REPEAT = 60
LEVELS = {
    "noise_scale": (1, 2, 3),
    "missing_fraction": (0, 0.1, 0.3),
    "initial_rr_swing": (0, 2, 5),
    "event_minutes": (2, 3, 8, 54),
}


@dataclass
class StressPatient:
    usual: np.ndarray
    shift: np.ndarray
    noise: np.ndarray
    dropout_draws: np.ndarray
    onset: int
    has_event: bool


def sample_patient(seed, has_event):
    rng = np.random.default_rng(seed)
    usual = rng.uniform([12, 95, 58], [20, 99, 90])
    shift = rng.uniform([5, 3, 7], [12, 7, 25]) * [1, -1, 1]
    onset = int(rng.integers(60, 481))
    noise = rng.normal(size=(MINUTES, 3)) * [0.55, 0.32, 2.0]
    return StressPatient(usual, shift, noise, rng.random((MINUTES, 3)), onset, has_event)


def replay(patient, *, noise_scale=1, missing_fraction=0, initial_rr_swing=0, event_minutes=54):
    """Change a single condition on a patient's shared background trace.

    Duration controls how long the full patient-specific shift is present. The
    post-event background retains its ordinary variation at every duration.
    """
    warmup = CONFIG["init_minutes"]
    noise = patient.noise.copy()
    noise[warmup:] *= noise_scale
    readings = patient.usual + noise
    readings[:warmup, 0] += np.where(np.arange(warmup) % 2, initial_rr_swing, -initial_rr_swing)
    truth = []
    if patient.has_event:
        end = patient.onset + event_minutes
        readings[patient.onset:end] += patient.shift
        truth.append((patient.onset, end))
    readings[:, 1] = np.minimum(readings[:, 1], 100)
    readings[warmup:] = np.where(patient.dropout_draws[warmup:] < missing_fraction,
                                 np.nan, readings[warmup:])
    frame = pd.DataFrame(np.round(readings, 1), columns=CHANNELS)
    frame.insert(0, "minute", np.arange(MINUTES))
    return frame, truth


def run():
    frozen = json.loads((ROOT / "configs/frozen.json").read_text())
    rows = []
    for repeat, seed_base in enumerate(SEED_BASES):
        for index in range(PATIENTS_PER_REPEAT):
            patient = sample_patient(seed_base + index, has_event=index % 2 == 0)
            for stressor, levels in LEVELS.items():
                for level in levels:
                    frame, truth = replay(patient, **{stressor: level})
                    feat = features(frame)
                    for method, setting in frozen.items():
                        result = infer(feat, method.split("-")[0], setting["scale"],
                                       temporal=method != "B3-no-slope")
                        counts, _, _ = measure(frame, truth, result, setting["threshold"])
                        rows.append(dict(repeat=repeat, seed_base=seed_base, stressor=stressor,
                                         level=level, method=method, baseline_failed=int(not feat.stable),
                                         **counts))
    runs = pd.DataFrame(rows)
    keys = ["stressor", "level", "method", "repeat", "seed_base"]
    cohort = runs.groupby(keys).agg(patients=("minutes", "size"),
                                    baseline_failures=("baseline_failed", "sum")).reset_index()
    summary = summarize(runs, keys).merge(cohort, on=keys, validate="one_to_one")
    results_dir = ROOT / "results"
    results_dir.mkdir(exist_ok=True)
    summary.to_csv(results_dir / "stress_sweep.csv", index=False)


if __name__ == "__main__":
    run()
