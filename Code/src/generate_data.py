"""Generate reproducible, fictional COMP 3106 replay data (Python standard library)."""

import argparse
import csv
import math
import random
from contextlib import ExitStack
from pathlib import Path

MINUTES = 720
FAMILIES = ("stable", "gradual", "abrupt", "transient", "noisy_missing", "contrasting_baseline")
# Held-out seed history: 4106000 (first draft, results viewed); 5106000, 6106000 and
# 7106000 (each viewed during the 2026-12-06 rule fixes, which exposed rule-design
# problems); 8106000 (final; generated after the rules, generator and selection rule
# were frozen). Report this history; do not tune against the final cohort.
SPLITS = {"development": ("DEV", 100, 3106000), "held-out": ("TEST", 200, 8106000)}


def trajectory(t, onset, duration, rise, recovery, shape):
    age = t - onset
    if not 0 <= age < duration:
        return 0.0
    level = min(1.0, (age + 1) / rise, (duration - age) / recovery)
    if shape == "two_stage" and level > 0.35 and age < rise:
        return 0.35 if level < 0.7 else (level - 0.7) * 2 + 0.4
    return level


def generate_split(root, split, repeat=0):
    prefix, count, seed_base = SPLITS[split]
    directory = root / split
    directory.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        def table(name, columns):
            file = stack.enter_context((directory / name).open("w", newline="", encoding="utf-8"))
            writer = csv.writer(file)
            writer.writerow(columns.split())
            return writer

        readings = table("observations.csv", "patient_id minute rr_bpm spo2_pct hr_bpm")
        patients = table("patients.csv", "patient_id seed scenario shape")
        events = table("events.csv", "patient_id onset_minute recovery_minute_exclusive")
        for index in range(count):
            seed = seed_base + index + repeat * 10000
            rng = random.Random(seed)
            patient = f"{prefix}-{index + 1:03}"
            family = FAMILIES[index % len(FAMILIES)]
            variant = index // len(FAMILIES)
            event = family in ("gradual", "abrupt") or (
                family in ("noisy_missing", "contrasting_baseline") and variant % 2 == 0
            )
            shape = "linear" if event else "none"
            if split == "held-out" and family == "gradual" and variant % 2 == 0:
                shape = "two_stage"
            patients.writerow((patient, seed, family, shape))
            onset = rng.randint(60, 480)
            duration = rng.randint(45, 165)
            rise = 2 if family == "abrupt" else rng.randint(18, 36)
            recovery = rng.randint(8, 18)
            if event:
                events.writerow((patient, onset, onset + duration))

            baseline = [rng.uniform(12, 20), rng.uniform(95, 99), rng.uniform(58, 90)]
            if family == "contrasting_baseline":
                # Unusually low or high usual readings, independent of whether an event occurs.
                if variant % 4 < 2:
                    baseline = [rng.uniform(10.5, 12), rng.uniform(97, 99), rng.uniform(50, 60)]
                else:
                    baseline = [rng.uniform(20, 23), rng.uniform(93, 95), rng.uniform(88, 98)]
            rr_shift = rng.uniform(5, 12)
            if family == "abrupt" and variant % 2:
                rr_shift = -rng.uniform(6, 10)
            shifts = (rr_shift, -rng.uniform(3, 7), rng.uniform(7, 25))
            variability = rng.uniform(0.7, 1.3)
            gap = onset + rng.randint(4, 15)
            gap_length = rng.randint(4, 12)
            gap_channel = rng.randrange(3)
            # Transient artifacts last 1-3 minutes at varying size and carry no event label.
            transient_minutes = rng.randint(1, 3)
            transient_level = rng.uniform(0.5, 1.0)
            # A second stream keeps the main readings unchanged by the frozen-sensor draws.
            extra = random.Random(seed * 7 + 1)
            freeze_channel = extra.randrange(3)
            freeze_start = onset + extra.randint(-20, 30)
            freeze_length = extra.randint(8, 20)
            frozen = None
            noisy = family == "noisy_missing"   # noisy from minute 0, so baselines can fail
            for minute in range(MINUTES):
                level = trajectory(minute, onset, duration, rise, recovery, shape) if event else 0.0
                if family == "transient" and onset <= minute < onset + transient_minutes:
                    level = transient_level
                values = []
                for channel, sigma in enumerate((0.55, 0.32, 2.0)):
                    noise = rng.gauss(0, sigma * variability * (2.5 if noisy else 1))
                    value = baseline[channel] + shifts[channel] * level + noise
                    value += 0.4 * sigma * math.sin(minute / 18 + channel)
                    value = min(value, 100) if channel == 1 else max(value, 1)
                    missing = noisy and (rng.random() < 0.035 or
                                         (channel == gap_channel and gap <= minute < gap + gap_length))
                    text = "" if missing else f"{value:.1f}"
                    # Noisy patients also get a frozen sensor: one channel repeats its last value.
                    if noisy and channel == freeze_channel and freeze_start <= minute < freeze_start + freeze_length:
                        frozen = frozen or text or f"{value:.1f}"
                        text = frozen
                    values.append(text)
                readings.writerow((patient, minute, *values))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "data")
    parser.add_argument("--repeat", type=int, choices=range(3), default=0)
    args = parser.parse_args()
    for split_name in SPLITS:
        generate_split(args.output, split_name, args.repeat)

