"""Twelve independent, hand-authored challenge replays (CASE-01 to CASE-12).

Run from the Code folder:  python src/challenges.py

Each case is a short script of "anchor" readings. Straight lines join the anchors
to make a 120-minute replay, and a small fixed jitter makes plateaus look like a
live monitor. The notes and event labels are for the scorer and the presenter;
the agent only ever sees observations.csv.
"""
import csv
from pathlib import Path
from typing import NamedTuple

import numpy as np

MINUTES = 120


class Case(NamedTuple):
    title: str
    note: str       # what the case is meant to show (written to notes.csv)
    anchors: list   # (minute, RR, SpO2, HR) points joined by straight lines
    events: list    # (onset, recovery_exclusive) true deterioration intervals
    gaps: list      # (start, end_exclusive, channel) blanked readings; channel 0=RR, 1=SpO2, 2=HR


A = (16, 98, 72)    # an ordinary resting reading: RR 16, SpO2 98, HR 72

CASES = [
    Case("Unusual stable baseline",
         "Higher usual RR and lower usual oxygen throughout. Check for nuisance alarms.",
         [(0, 21, 94, 82)], [], []),
    Case("Gradual combined change",
         "After a quiet start, RR rises while oxygen falls. Look for a sustained alert.",
         [(0, *A), (44, *A), (70, 25, 91, 94), (88, 25, 91, 94), (99, *A)], [(45, 99)], []),
    Case("Abrupt slow breathing",
         "An abrupt RR drop should activate the absolute override immediately.",
         [(0, *A), (59, *A), (60, 6, 97, 70), (75, 6, 97, 70), (76, *A)], [(60, 76)], []),
    Case("Two-minute artifact",
         "A brief moderate excursion tests the three-sample persistence rule.",
         [(0, *A), (49, *A), (50, 22, 94, 87), (51, 22, 94, 87), (52, *A)], [], []),
    Case("Oxygen sensor dropout and freeze",
         "Oxygen disappears, then the sensor repeats one value. Both gaps must be shown as unavailable, not normal.",
         [(0, *A)], [], [(48, 64, 1)]),
    Case("Oxygen-only decline",
         "Oxygen falls slowly while RR and HR stay stable. Inspect any detection delay.",
         [(0, *A), (39, *A), (70, 16, 90, 72), (86, 16, 90, 72), (95, *A)], [(40, 95)], []),
    Case("Isolated heart-rate rise",
         "A sustained HR rise without respiratory change tests for nuisance alerts.",
         [(0, *A), (44, *A), (54, 16, 98, 105), (88, 16, 98, 105), (95, *A)], [], []),
    Case("Unstable initialization",
         "Early alternating RR levels invalidate the reference. A later extreme must still alert.",
         [(0, 10, 98, 72), (8, 23, 98, 72), (16, 10, 98, 72), (25, 23, 98, 72), (30, *A), (59, *A),
          (60, 6, 97, 75), (75, 6, 97, 75), (76, *A)], [(60, 76)], []),
    Case("Incomplete initialization",
         "Only ten initial oxygen readings exist. Check fallback and later oxygen override.",
         [(0, *A), (54, *A), (55, 19, 85, 85), (71, 19, 85, 85), (72, *A)], [(55, 72)], [(0, 20, 1)]),
    Case("Recovery before acknowledgment",
         "Leave the alarm unacknowledged through recovery; the sound should remain latched.",
         [(0, *A), (39, *A), (40, 28, 86, 110), (55, 28, 86, 110), (56, *A)], [(40, 56)], []),
    Case("Acknowledgment during worsening",
         "Acknowledge during the episode; concern should remain active while readings worsen.",
         [(0, *A), (39, *A), (40, 27, 87, 99), (75, 32, 83, 111), (86, 32, 83, 111), (87, *A)], [(40, 87)], []),
    Case("Two episodes after recovery",
         "A sustained recovery separates two independently labelled episodes. Verify re-arming.",
         [(0, *A), (39, *A), (40, 27, 87, 101), (47, 27, 87, 101), (48, *A), (74, *A), (75, 27, 87, 101),
          (95, 27, 87, 101), (96, *A)], [(40, 48), (75, 96)], []),
]

# Small fixed jitter (RR, SpO2, HR) so plateaus look like a live monitor. Without it a
# flat line would be indistinguishable from a frozen sensor.
JITTER = (0.3, 0.2, 1.0)
FROZEN = {5: (70, 90, 1)}   # case number -> (start, end_exclusive, channel) where the value repeats


def readings(number, case):
    """Minute-by-minute (RR, SpO2, HR) for one case; NaN marks a missing reading."""
    times = np.arange(MINUTES)
    anchors = np.array(case.anchors)
    values = np.column_stack([np.interp(times, anchors[:, 0], anchors[:, i]) for i in (1, 2, 3)])
    values += np.random.default_rng(3106 + number).normal(size=values.shape) * JITTER
    values = np.round(values, 1)
    if number in FROZEN:
        start, end, channel = FROZEN[number]
        values[start:end, channel] = values[start, channel]
    for start, end, channel in case.gaps:
        values[start:end, channel] = np.nan
    return values


def write_cases(directory):
    """Write observations.csv, events.csv and notes.csv for all twelve cases."""
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / 'observations.csv').open('w', newline='') as obs_file, \
         (directory / 'events.csv').open('w', newline='') as event_file, \
         (directory / 'notes.csv').open('w', newline='') as note_file:
        observations, events, notes = map(csv.writer, (obs_file, event_file, note_file))
        observations.writerow(['patient_id', 'minute', 'rr_bpm', 'spo2_pct', 'hr_bpm'])
        events.writerow(['patient_id', 'onset_minute', 'recovery_minute_exclusive'])
        notes.writerow(['patient_id', 'title', 'stress_note'])
        for number, case in enumerate(CASES, 1):
            patient = f'CASE-{number:02}'
            notes.writerow([patient, case.title, case.note])
            events.writerows((patient, start, end) for start, end in case.events)
            for minute, row in enumerate(readings(number, case)):
                observations.writerow([patient, minute, *['' if np.isnan(v) else v for v in row]])


if __name__ == '__main__':
    write_cases(Path(__file__).resolve().parents[1] / 'data' / 'challenge-cases')
