"""The whole experiment: tune on development data, lock in the settings, then test on data we haven't touched.

Run it from the Code folder:  python src/evaluate.py

What ``run`` does, step by step:

1. Try every detector on the development data across a grid of settings
   (alarm cutoffs x membership scales).
2. Pick one setting per detector with ``select`` and save it to ``configs/frozen.json``.
   From here on those settings are locked ("frozen"), no more tweaking.
3. Score three held-out repeats with the frozen settings. Repeat 0 is the CSV on
   disk; repeats 1 and 2 get regenerated into a temp folder on the fly.
4. Score the twelve hand-written challenge cases.
5. Write every results table into ``results/`` (see results/README.md for what's what).

Tuning and testing are kept separate on purpose. If we tuned on the same data we
report, the numbers would look better than they really are.
"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from agent import ROOT, CONFIG, features, infer, alarm_episodes
from generate_data import generate_split

# 'B3-no-slope' is B3 with the RR trend switched off (the ablation), so we can
# see how much the trend actually helps.
METHODS = ('B1', 'B2', 'B3', 'B3-no-slope')
RESULTS = ROOT / 'results'
# The raw counts we add up across patients. Metrics are calculated from the SUMS,
# not averaged per patient, so patients with more events count more.
COUNT_COLUMNS = ['minutes', 'events', 'alarms', 'hits', 'delay_sum']


# ---------------------------------------------------------------------------
# Reading replays


def read_cases(directory):
    """Go through a data folder and yield (patient_id, observations, true_event_intervals, scenario) per replay.

    The generated splits describe their patients in patients.csv (column 'scenario');
    the challenge cases use notes.csv (column 'title') instead, so we handle both.
    """
    observations = pd.read_csv(directory / 'observations.csv')
    events = pd.read_csv(directory / 'events.csv')
    meta_file = directory / ('patients.csv' if (directory / 'patients.csv').exists() else 'notes.csv')
    meta = pd.read_csv(meta_file).set_index('patient_id')
    for patient, frame in observations.groupby('patient_id', sort=False):
        # The ground truth: when each real deterioration event started and ended.
        # The detectors never see this; it's only used for marking.
        rows = events[events.patient_id == patient]
        truth = list(zip(rows.onset_minute, rows.recovery_minute_exclusive))
        info = meta.loc[patient]
        scenario = info.get('scenario', info.get('title'))
        yield patient, frame.reset_index(drop=True), truth, scenario


# ---------------------------------------------------------------------------
# Scoring one replay


def match(starts, truth):
    """Work out which alarms actually caught a real event.

    Each event (onset, recovery_exclusive) grabs the earliest unused alarm that
    starts inside it, and each alarm can only get credit for one event (no
    double-dipping). Returns {event index: delay in minutes} for the caught events.
    """
    remaining = set(range(len(starts)))
    delays = {}
    for event, (onset, recovery) in enumerate(truth):
        hit = next((j for j in sorted(remaining) if onset <= starts[j] < recovery), None)
        if hit is not None:
            remaining.remove(hit)
            delays[event] = int(starts[hit] - onset)   # how late the alarm was, in minutes
    return delays


def measure(frame, truth, result, threshold):
    """The raw counts for one replay at one cutoff, plus the alarm start times and delays."""
    episodes = alarm_episodes(result, threshold)
    starts = [start for start, _ in episodes]
    delays = match(starts, truth)
    counts = dict(minutes=len(frame), events=len(truth), alarms=len(starts), hits=len(delays),
                  delay_sum=sum(delays.values()))
    return counts, starts, delays


def metrics(totals):
    """Turn the summed counts into the numbers we report (NaN if we'd be dividing by zero).

    recall         = caught events / all events          (how many problems we noticed)
    precision      = caught events / all alarms          (how many alarms were real)
    false_per_day  = alarms that caught nothing, scaled to a 24 h day (1440 minutes)
    missed         = events no alarm caught
    delay_min      = average minutes from event onset to the alarm, for caught events
    """
    events, hits, alarms = totals['events'], totals['hits'], totals['alarms']
    return dict(recall=hits / events if events else np.nan,
                precision=hits / alarms if alarms else np.nan,
                false_per_day=(alarms - hits) * 1440 / totals['minutes'],
                missed=events - hits,
                delay_min=totals['delay_sum'] / hits if hits else np.nan)


# ---------------------------------------------------------------------------
# Scoring a whole folder


def score_cases(directory, settings, tuning=False):
    """Score every replay in `directory` for every detector and setting.

    `settings` maps detector -> {scale: [cutoffs]}. Returns one row of counts per
    (detector, scale, cutoff, patient), and (unless we're tuning) one row per
    alarm list, so we can look at individual alarms later.
    """
    rows, examples = [], []
    for patient, frame, truth, scenario in read_cases(directory):
        # Features don't depend on the detector, so work them out once per patient.
        feat = features(frame)
        for method, scales in settings.items():
            for scale, thresholds in scales.items():
                detector = method.split('-')[0]                  # 'B3-no-slope' runs B3 ...
                result = infer(feat, detector, scale, method != 'B3-no-slope')   # ... with the slope turned off
                # The score doesn't change with the cutoff, so infer once and try every cutoff on it.
                for threshold in thresholds:
                    counts, starts, delays = measure(frame, truth, result, threshold)
                    rows.append(dict(method=method, scale=scale, threshold=threshold, patient=patient,
                                     scenario=scenario, **counts))
                    if not tuning:
                        examples.append(dict(method=method, threshold=threshold, patient=patient,
                                             starts=json.dumps(starts), delays=json.dumps(delays)))
    return pd.DataFrame(rows), pd.DataFrame(examples)


def summarize(rows, keys):
    """Add up the counts within each group of `keys`, then tack on the metrics."""
    totals = rows.groupby(keys)[COUNT_COLUMNS].sum()
    return totals.join(totals.apply(lambda row: pd.Series(metrics(row)), axis=1)).reset_index()


def select(candidates):
    """How we pick one setting per detector using only the development data.

    1. Keep settings whose development recall is at least CONFIG['min_dev_recall']
       (missing real problems is the worst outcome, so that's the first filter).
    2. Of those, take the fewest false alarms per day.
    3. Tie? Shortest delay. Still tied? Higher threshold, then narrower scale.
    If nothing reaches the recall floor, just keep whatever has the highest recall.
    """
    ok = candidates[candidates.recall >= CONFIG['min_dev_recall']]
    if ok.empty:
        ok = candidates[candidates.recall == candidates.recall.max()]
    best = ok.sort_values(['false_per_day', 'delay_min', 'threshold', 'scale'],
                          ascending=[True, True, False, True]).iloc[0]
    return dict(scale=float(best.scale), threshold=float(best.threshold))


# ---------------------------------------------------------------------------
# The full experiment


def tune_on_development(keys):
    """Steps 1-2: try the whole settings grid on development data and lock in one setting per detector."""
    # The grid: every cutoff in CONFIG['thresholds'] x every stretch in
    # CONFIG['membership_scales']. B1 has no fuzzy terms to stretch, so it only gets scale 1.
    grid = {method: {scale: CONFIG['thresholds']
                     for scale in ([1.] if method == 'B1' else CONFIG['membership_scales'])}
            for method in METHODS}
    development, _ = score_cases(ROOT / 'data/development', grid, tuning=True)
    candidates = summarize(development, keys)
    candidates.to_csv(RESULTS / 'development_sweep.csv', index=False)
    frozen = {method: select(group) for method, group in candidates.groupby('method')}
    # For the ablation, the no-slope version reuses the full B3 settings, so the
    # ONLY difference between the two is the slope.
    frozen['B3-no-slope'] = frozen['B3'].copy()
    # configs/frozen.json is generated here, don't hand-edit it (it gets overwritten
    # every run). It looks like {"B3": {"scale": 1.15, "threshold": 75.0}, ...}:
    #   scale      how much the fuzzy terms are stretched (only matters for B2/B3)
    #   threshold  the concern score (0-100) that counts as "high" for alarms
    # The dashboard (demo.py) and the stress tests read this file too.
    (ROOT / 'configs/frozen.json').write_text(json.dumps(frozen, indent=2))
    return frozen


def paired_delays(detail, repeat):
    """B3's delay minus another detector's delay, only on events both of them caught.

    Comparing on the same events keeps it fair: negative = B3 was faster, positive = B3 was slower.
    """
    paired = []
    for patient, group in detail.groupby('patient'):
        delays = {row.method: json.loads(row.delays) for row in group.itertuples()}
        for other in ('B1', 'B2', 'B3-no-slope'):
            # '&' on dict keys = the events both detectors caught.
            for event in delays['B3'].keys() & delays[other].keys():
                paired.append(dict(repeat=repeat, patient=patient, event=event, other=other,
                                   b3_minus_other_min=delays['B3'][event] - delays[other][event]))
    return paired


def run():
    """Run the whole experiment start to finish and write everything to results/."""
    RESULTS.mkdir(exist_ok=True)
    keys = ['method', 'scale', 'threshold']
    frozen = tune_on_development(keys)

    def at_frozen_cutoff(table):
        # Keep only the rows where each detector is at its own locked-in cutoff.
        return table[table.threshold == table.method.map(lambda method: frozen[method]['threshold'])]

    # Step 3: the held-out repeats. We still run every cutoff (at each frozen scale)
    # because the report figure shows the whole trade-off curve, but the headline
    # numbers only use the frozen cutoff.
    sweep = {method: {setting['scale']: CONFIG['thresholds']} for method, setting in frozen.items()}
    selected, paired = [], []
    with TemporaryDirectory() as temp:
        for repeat in range(3):
            directory = ROOT / 'data/held-out'
            if repeat:
                # Repeats 1 and 2 aren't saved to disk; we generate them fresh into the temp folder.
                generate_split(Path(temp), 'held-out', repeat=repeat)
                directory = Path(temp) / 'held-out'
            rows, detail = score_cases(directory, sweep)
            rows['repeat'] = repeat
            summarize(rows, keys + ['repeat']).to_csv(RESULTS / f'held_out_sweep_{repeat}.csv', index=False)
            selected.append(at_frozen_cutoff(rows))
            detail = at_frozen_cutoff(detail)
            detail.to_csv(RESULTS / f'episodes_{repeat}.csv', index=False)
            paired.extend(paired_delays(detail, repeat))

    # Merge the repeats into the summary tables: per repeat, mean and SD across
    # repeats, broken down by scenario, and the paired timing comparison.
    selected = pd.concat(selected)
    totals = summarize(selected, ['method', 'repeat'])
    totals.to_csv(RESULTS / 'per_repeat.csv', index=False)
    reported = ['recall', 'precision', 'false_per_day', 'delay_min', 'missed']
    totals.groupby('method')[reported].agg(['mean', 'std']).to_csv(RESULTS / 'mean_sd.csv')
    summarize(selected, ['method', 'scenario']).to_csv(RESULTS / 'by_scenario.csv', index=False)
    pd.DataFrame(paired).to_csv(RESULTS / 'paired_timing.csv', index=False)

    # Step 4: the challenge cases, at the frozen settings only (no sweep needed here).
    single = {method: {setting['scale']: [setting['threshold']]} for method, setting in frozen.items()}
    challenge, examples = score_cases(ROOT / 'data/challenge-cases', single)
    challenge.merge(examples, on=['method', 'threshold', 'patient']).to_csv(
        RESULTS / 'challenge_results.csv', index=False)
    print(totals.to_string(index=False))


if __name__ == '__main__':
    run()
