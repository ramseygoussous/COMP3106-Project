"""The respiratory monitoring agent: features, Mamdani fuzzy rules and alarm logic.

There are two ways to run the exact same logic here:

* ``features`` + ``infer`` score a whole replay in one go. That's still fair
  (causal), because the value at minute t only ever looks at minutes 0..t, so
  nothing peeks into the future.
* ``MonitoringAgent`` is the "proper" model-based agent. It gets one observation
  per minute and keeps its own memory: the reading history, the frozen baseline,
  how many high/low scores in a row it has seen, whether a concern episode is
  open, and the on-call queue.

The three detectors we compare:

* B1  plain fixed limits on the raw vitals, the same for every patient (the dumb baseline)
* B2  the fuzzy rules below, but measured against an "average patient" (CONFIG['population'])
* B3  the same fuzzy rules, but measured against each patient's own 30-minute median
"""
import json
from pathlib import Path
from time import monotonic
from typing import NamedTuple

import numpy as np
import pandas as pd
import skfuzzy as fuzz

# ROOT is the Code folder (this file lives in Code/src, so go up one level).
ROOT = Path(__file__).resolve().parents[1]

# All the hand-picked design settings live in configs/design.json 
#   population            "typical patient" reference for B2: [RR, SpO2, HR]
#   init_minutes          warm-up length; the personal baseline is the median of these minutes
#   min_initial_readings  how many real readings each channel needs during warm-up
#                         for the baseline to count (24 of 30 = up to 6 missing is fine)
#   max_initial_iqr       max spread (IQR) per channel during warm-up; if the patient
#                         was bouncing around more than this, the baseline is "unstable"
#   stale_minutes         same exact value repeated for longer than this = probably a
#                         stuck sensor, so we treat it as missing
#   slope_window          how many minutes back we look to measure the RR trend
#   absolute              hard safety limits (rr_min, rr_max, spo2_min, hr_max); crossing
#                         one is an instant alarm no matter what the fuzzy rules say
#   terms                 the fuzzy membership shapes, [a, b, c, d] per term (see `membership`)
#   persistence           how many high scores in a row before an alarm opens
#   recovery_samples      how many low scores in a row before an alarm closes
#   recovery_margin       the score has to drop this far *below* the threshold to count
#                         as "low", so alarms don't flicker on and off at the cutoff
#   thresholds            alarm cutoffs we try out during tuning (used by evaluate.py)
#   membership_scales     how much we stretch the fuzzy terms during tuning (evaluate.py)
#   min_dev_recall        the recall a setting must reach on development data to be picked
CONFIG = json.loads((ROOT / 'configs/design.json').read_text())
CHANNELS = ['rr_bpm', 'spo2_pct', 'hr_bpm']

# ---------------------------------------------------------------------------
# The output side: a 0-100 concern score. It's a fuzzy score, NOT a probability,
# so "70" just means "pretty worried", not "70% chance of anything".
# low / medium / high are the three output shapes the rules can push toward.
OUTPUT = np.arange(101.)
CONCERN = {'low': fuzz.trapmf(OUTPUT, [0, 0, 15, 40]),
           'medium': fuzz.trimf(OUTPUT, [20, 50, 80]),
           'high': fuzz.trapmf(OUTPUT, [55, 80, 100, 100])}
SETS = np.array(list(CONCERN.values()))
LEVELS = list(CONCERN)


class Rule(NamedTuple):
    """One fuzzy rule: IF every group is true THEN concern is `then`.

    `when` is a tuple of groups. Inside a group the terms are ORed together (take
    the max), and the groups are ANDed together (take the min). Terms are written
    as 'input.term', like 'spo2_drop.small' (the shapes are in design.json).
    """
    name: str
    when: tuple
    then: str


# The idea behind the rule base: one vital sign changing by itself = medium concern.
# RR changing AND SpO2 changing (or HR plus one of them) = high concern, because
# several things going wrong together is a much bigger red flag.
# The "alone" rules require the other signal to be normal, so medium and high hardly
# ever fire at the same time. That matters: if both fired, the centroid would get
# dragged down to about 67 and the score could never reach the top.
RULES = [
    Rule('quiet readings', (('rr_change.steady',), ('spo2_drop.none',), ('rr_trend.stable',)), 'low'),
    Rule('RR rise alone', (('rr_change.small_rise', 'rr_change.large_rise'), ('spo2_drop.none',)), 'medium'),
    Rule('RR rising alone', (('rr_trend.rising',), ('spo2_drop.none',)), 'medium'),
    Rule('RR below reference alone', (('rr_change.below',), ('spo2_drop.none',)), 'medium'),
    Rule('small SpO2 drop alone', (('spo2_drop.small',), ('rr_change.steady',)), 'medium'),
    Rule('large SpO2 drop alone', (('spo2_drop.large',), ('rr_change.steady',), ('spo2_level.normal',)), 'medium'),
    Rule('low SpO2 without a drop', (('spo2_level.low',), ('spo2_drop.none',)), 'medium'),
    Rule('small RR rise + small SpO2 drop', (('rr_change.small_rise',), ('spo2_drop.small',)), 'medium'),
    Rule('RR below reference + SpO2 drop', (('rr_change.below',), ('spo2_drop.small', 'spo2_drop.large')), 'high'),
    Rule('large RR rise + SpO2 drop', (('rr_change.large_rise',), ('spo2_drop.small', 'spo2_drop.large')), 'high'),
    Rule('RR rise + large SpO2 drop', (('rr_change.small_rise', 'rr_change.large_rise'), ('spo2_drop.large',)), 'high'),
    Rule('RR rising + SpO2 drop', (('rr_trend.rising',), ('spo2_drop.small', 'spo2_drop.large')), 'high'),
    Rule('large SpO2 drop + low SpO2', (('spo2_drop.large',), ('spo2_level.low',)), 'high'),
    Rule('HR rise + large RR rise', (('hr_change.elevated',), ('rr_change.large_rise',)), 'high'),
    Rule('HR rise + low SpO2', (('hr_change.elevated',), ('spo2_level.low',)), 'high'),
]
# Quick lookups so we don't keep looping over RULES: each rule's name, and which
# output level (0 = low, 1 = medium, 2 = high) it points at.
RULE_NAMES = [rule.name for rule in RULES]
RULE_LEVEL = np.array([LEVELS.index(rule.then) for rule in RULES])


def membership(x, points):
    """How much x belongs to a trapezoid shape [a, b, c, d], from 0 (not at all) to 1 (fully).
first h
    Picture a flat-topped hill: the degree goes up from 0 at a to 1 at b, stays at 1
    until c, then slides back to 0 at d. If b == c it's just a triangle. A None means
    that side never comes back down (an "open shoulder"), e.g. "large_rise" stays at 1
    forever once you're past b.
    """
    a, b, c, d = points
    x = np.asarray(x, dtype=float)
    # Left edge going up, right edge going down; the actual degree is whichever is lower.
    left = np.ones_like(x) if a is None else np.clip((x - a) / (b - a), 0, 1)
    right = np.ones_like(x) if d is None else np.clip((d - x) / (d - c), 0, 1)
    return np.minimum(left, right)


def describe_rule(rule):
    """Turn a rule into readable IF/THEN English for the dashboard and the report."""
    def term(name):
        # 'rr_change.small_rise' -> 'rr change is small rise'
        variable, label = name.split('.')
        return f"{variable.replace('_', ' ')} is {label.replace('_', ' ')}"
    groups = [' or '.join(term(t) for t in group) for group in rule.when]
    # Wrap OR groups in brackets so the AND/OR mix isn't ambiguous.
    groups = [f'({g})' if ' or ' in g else g for g in groups]
    return f"IF {' AND '.join(groups)} THEN concern is {rule.then}"


# ---------------------------------------------------------------------------
# Features: cleaning up the raw readings and working out the baseline and trend


class Features(NamedTuple):
    data: np.ndarray       # minutes x 3 readings; missing or stale ones are NaN
    reference: np.ndarray  # the patient's frozen baseline: median of the first 30 minutes (RR, SpO2, HR)
    stable: bool           # True if that baseline passed the "was the patient calm enough" check
    slope: np.ndarray      # how fast RR changed per minute over the last 15 minutes (NaN if there was a gap)
    stale: np.ndarray      # minutes x 3, True where we flagged a stuck/repeated value


def stale_mask(values, limit):
    """Flag readings where a channel has shown the exact same number for more than `limit` minutes.

    Real vitals wiggle a bit, so a perfectly flat line usually means a stuck sensor.
    """
    n = len(values)
    index = np.arange(n)
    same = np.zeros(n, dtype=bool)
    same[1:] = values[1:] == values[:-1]          # NaN never equals NaN, so a gap restarts the count
    # For every minute, find where the current run of identical values started...
    run_start = np.maximum.accumulate(np.where(same, 0, index))
    # ...and flag it if that run has gone on too long.
    return (index - run_start + 1) > limit


def features(frame):
    """Work out all the features for one replay (columns: minute, rr_bpm, spo2_pct, hr_bpm).

    Everything here is causal: minute t only uses minutes 0..t.
    """
    # We need exactly one row per minute starting at 0, otherwise the minute
    # arithmetic below breaks. Missing readings should be blank, not skipped.
    minute = frame.minute.to_numpy()
    if not np.array_equal(minute, np.arange(len(frame))):
        raise ValueError('Supply a complete minute index starting at zero; leave missing readings blank.')
    data = frame[CHANNELS].to_numpy(dtype=float, copy=True)
    stale = np.column_stack([stale_mask(data[:, c], CONFIG['stale_minutes']) for c in range(3)])
    data[stale] = np.nan                           # a stuck reading counts as missing, NOT as normal

    # Personal baseline = median of the warm-up minutes. It only counts as "stable"
    # if we have the full warm-up, enough real readings in each channel, and the
    # spread (IQR) wasn't too wild. Otherwise B3 can't trust it.
    n_init = CONFIG['init_minutes']
    init = pd.DataFrame(data[:n_init], columns=CHANNELS)
    reference = init.median().to_numpy()
    spread = (init.quantile(.75) - init.quantile(.25)).to_numpy()
    stable = bool(len(init) == n_init
                  and np.all(init.count() >= CONFIG['min_initial_readings'])
                  and np.all(spread <= CONFIG['max_initial_iqr']))

    # RR slope = (RR now - RR w minutes ago) / w. We only trust it when every minute
    # in that window has a real reading; any gap and the slope becomes NaN (unknown).
    w = CONFIG['slope_window']
    rr = pd.Series(data[:, 0])
    slope = (rr.diff(w) / w).to_numpy(copy=True)
    slope[rr.rolling(w + 1).count().fillna(0).to_numpy() < w + 1] = np.nan
    return Features(data, reference, stable, slope, stale)


# ---------------------------------------------------------------------------
# Inference: turning features into a concern score every minute


class Inference(NamedTuple):
    score: np.ndarray        # 0-100 concern; 100 on an absolute override; NaN when we didn't score
    override: np.ndarray     # True where a hard safety limit was crossed
    reason: np.ndarray       # short explanation: the strongest rule, the override, or why there's no score
    complete: np.ndarray     # True where all three readings were available
    strengths: np.ndarray    # rules x minutes: how strongly each rule fired (empty for B1)
    inputs: dict             # input name -> the values fed into the memberships (empty for B1)


def fuzzy_inputs(feat, reference, scale, temporal):
    """Build the numbers the fuzzy rules look at

    inputs are "how far from the reference are we". Dividing by `scale` stretches
    the fuzzy terms: scale > 1 makes the agent more relaxed about small changes.
    `temporal=False` turns off the RR trend (used for the no-slope ablation).
    """
    rr, spo2, hr = feat.data.T
    trend = feat.slope / scale if temporal else np.full(len(rr), np.nan)
    return {'rr_change': (rr - reference[0]) / scale,
            'rr_trend': trend,
            'spo2_drop': (reference[1] - spo2) / scale,   # positive = SpO2 went DOWN
            'spo2_level': spo2,                           # raw SpO2, not scaled, since "low" is an absolute idea
            'hr_change': (hr - reference[2]) / scale}


def term_degrees(inputs):
    """Membership degree for every term at every minute ('rr_change.steady' -> array of 0..1).

    If the RR trend is unknown (gap in the data) we
    call it fully "stable" and not "rising" at all.
    """
    degrees = {}
    for variable, terms in CONFIG['terms'].items():
        for label, points in terms.items():
            degrees[f'{variable}.{label}'] = np.nan_to_num(membership(inputs[variable], points))
    unknown = ~np.isfinite(inputs['rr_trend'])
    degrees['rr_trend.stable'] = np.where(unknown, 1., degrees['rr_trend.stable'])
    degrees['rr_trend.rising'] = np.where(unknown, 0., degrees['rr_trend.rising'])
    return degrees


def rule_strengths(degrees):
    """How strongly each rule fires each minute: max inside an OR group, min across the AND groups."""
    out = []
    for rule in RULES:
        groups = [np.max([degrees[t] for t in group], axis=0) for group in rule.when]
        out.append(np.min(groups, axis=0))
    return np.array(out)


def centroid_score(strengths):
    """The Mamdani step: make the rule strengths into a single 0-100 number.

    1. For each output level, take the strongest rule pointing at it.
    2. Chop the output shape off at that height ("clipping").
    3. Merge the chopped shapes by taking the max -> one combined blob.
    4. The score is the blob's centre of mass (centroid).

    We do the centroid maths by hand (exact for straight-line pieces on the 0..100
    grid) because it's way faster than looping skfuzzy over every minute."""

    heights = np.array([strengths[RULE_LEVEL == i].max(axis=0) for i in range(len(LEVELS))])
    surface = np.max(np.minimum(heights[:, :, None], SETS[:, None, :]), axis=0)
    # Between grid points x and x+1 the blob is a straight line from `left` to `right`,
    # so each slice is a trapezoid with an exact area and moment.
    left, right = surface[:, :-1], surface[:, 1:]
    area = (left + right) * .5
    moment = area @ OUTPUT[:-1] + ((left + 2 * right) / 6).sum(axis=1)
    total = area.sum(axis=1)
    # Centroid = moment / area. If nothing fired at all (area 0), just call it 0.
    return np.divide(moment, total, out=np.zeros(len(total)), where=total > 0)


def infer(feat, method, scale=1., temporal=True):
    """Score every minute of a replay with detector `method` ('B1', 'B2' or 'B3')."""
    rr, spo2, hr = feat.data.T
    n = len(rr)
    # Hard safety limits first: crossing any of these is an instant max-concern
    # alarm for every detector, no fuzzy logic involved.
    lim = CONFIG['absolute']
    with np.errstate(invalid='ignore'):
        override = (rr <= lim['rr_min']) | (rr >= lim['rr_max']) | (spo2 <= lim['spo2_min']) | (hr >= lim['hr_max'])
    complete = np.isfinite(feat.data).all(axis=1)
    # Every detector sits out the same 30-minute warm-up so the comparison is fair.
    # Only B3 actually needs a stable personal baseline; if that check fails, B3
    # just falls back to the absolute overrides.
    ready = np.arange(n) >= CONFIG['init_minutes']
    if method == 'B3':
        ready &= feat.stable

    if method == 'B1':
        # B1: one fixed set of raw-value limits for everyone. Each vital gets a
        # 0-1 ramp between "fine" and "bad", and the score is the worst one x 100.
        # Picking a score cutoff then basically picks a set of raw limits.
        def ramp(x, start, end):
            return np.clip((x - start) / (end - start), 0, 1)
        # The minus signs flip the ramps so LOW RR and LOW SpO2 count as bad.
        bands = np.array([ramp(rr, 18, 29), ramp(-rr, -13, -8), ramp(-spo2, -97, -88), ramp(hr, 85, 130)])
        score = 100 * np.nanmax(np.nan_to_num(bands, nan=0.), axis=0)
        reason = np.full(n, 'fixed vital-sign limit', dtype=object)
        strengths, inputs = np.empty((0, n)), {}
    else:
        # B2 and B3 run the same fuzzy pipeline; the only difference is what "normal"
        # means: the population average for B2, the patient's own baseline for B3.
        reference = feat.reference if method == 'B3' else np.array(CONFIG['population'], dtype=float)
        inputs = fuzzy_inputs(feat, reference, scale, temporal)
        strengths = rule_strengths(term_degrees(inputs))
        score = centroid_score(strengths)
        # The explanation is the strongest rule. The tiny 1e-6 nudge breaks ties
        # toward the higher concern level, so we explain with the scarier rule.
        best = np.argmax(strengths + RULE_LEVEL[:, None] * 1e-6, axis=0)
        reason = np.array(RULE_NAMES, dtype=object)[best]

    # No score during warm-up or when a reading is missing; overrides still win and
    # get 100. The reasons are layered so the most important one is what you see.
    score = np.where(complete & ready, score, np.nan)
    reason = np.where(~ready, 'initializing / baseline unavailable', reason)
    reason = np.where(~complete, 'reading unavailable', reason)
    return Inference(np.where(override, 100., score), override,
                     np.where(override, 'absolute override', reason), complete, strengths, inputs)


# ---------------------------------------------------------------------------
# Alarm episodes: turning a wiggly score into "alarm on" / "alarm off" stretches


def episodes(score, override, threshold):
    """Find concern episodes as (start, end) minute pairs, end not included.

    An episode opens once we've seen `persistence` valid scores >= threshold in a
    row (so one random spike doesn't set it off), or straight away on an override.
    It closes after `recovery_samples` scores in a row below threshold - margin.
    NaN (no score) counts as neither high nor low; it just breaks the streak.
    """
    def ends(mask, n):
        # Minutes where the last n values of `mask` were ALL True (a sliding-window count).
        return np.flatnonzero(np.convolve(mask.astype(int), np.ones(n, dtype=int))[:len(mask)] == n)
    with np.errstate(invalid='ignore'):
        triggers = np.union1d(ends(score >= threshold, CONFIG['persistence']), np.flatnonzero(override))
        clears = ends(score < threshold - CONFIG['recovery_margin'], CONFIG['recovery_samples'])
    # Walk through time: find the next trigger after the last episode ended, then the
    # next clear after that trigger. Repeat until there are no triggers left.
    found, last = [], -1
    while True:
        pos = np.searchsorted(triggers, last, side='right')
        if pos == len(triggers):
            break
        start = int(triggers[pos])
        pos = np.searchsorted(clears, start, side='right')
        # Never cleared? Then the episode runs to the end of the replay.
        last = int(clears[pos]) if pos < len(clears) else len(score)
        found.append((start, last))
    return found


def recovery_score(result):
    """The score we use to decide whether things have recovered.

    A complete reading that just isn't scored (warm-up, or B3 with a bad baseline)
    counts as safe (0), otherwise an override-only alarm could never close.
    Missing data never counts as safe though: no reading means no all-clear.
    """
    return np.where(np.isnan(result.score) & result.complete, 0., result.score)


def alarm_episodes(result, threshold):
    """Shortcut: the alarm episodes for one replay's Inference."""
    return episodes(recovery_score(result), result.override, threshold)


# ---------------------------------------------------------------------------
# Notifications and the step-by-step agent


class AlarmRecord(NamedTuple):
    patient: str                # whose alarm it was
    action_replay_minute: int   # the minute on whatever replay was on screen when the action happened
    action: str                 # what happened (queued / acknowledged)
    onset: int                  # the minute the alarm started on its own replay
    action_patient: str         # which patient was on screen when the action happened
    session_seconds: float      # wall-clock time since the session started (survives patient switches/restarts)


class AlarmQueue:
    """A pretend on-call pager queue. An alarm stays pending ("latched") until someone acknowledges it.

    Heads up: acknowledging just silences the notification. It does NOT end the
    concern episode; that only ends when the vitals actually recover.
    """
    def __init__(self):
        self.pending = []      # (patient, onset minute) waiting to be acknowledged
        self.log = []          # every AlarmRecord, so we can see what happened afterwards
        self.started_at = monotonic()

    def trigger(self, minute, patient=''):
        """Page the (simulated) on-call staff about a new alarm."""
        self.pending.append((patient, minute))
        self.log.append(AlarmRecord(patient, minute, 'queued for simulated on-call staff',
                                    minute, patient, monotonic() - self.started_at))

    def acknowledge(self, minute, patient=''):
        """Operator hit "Acknowledge": log every pending alarm as seen, then clear the queue."""
        elapsed = monotonic() - self.started_at
        for who, onset in self.pending:
            self.log.append(AlarmRecord(who, minute, 'acknowledged by operator', onset,
                                        patient, elapsed))
        self.pending.clear()


class Step(NamedTuple):
    """What the agent reports back after each new observation."""
    minute: int
    score: float
    override: bool
    reason: str
    episode_active: bool
    opened: bool           # True if a brand-new concern episode (and notification) started this minute


class MonitoringAgent:
    """The model-based agent: it gets one observation per minute and remembers stuff between minutes.

    What it remembers: the reading history, the frozen baseline (from `features`),
    how many high and low scores in a row it has seen, the currently open episode,
    and the on-call queue. To score, it just reruns `features` and `infer` on the
    whole history, so the live agent behaves exactly like the one we evaluated.
    """
    def __init__(self, method='B3', scale=1., threshold=55., temporal=True, queue=None, patient=''):
        self.method, self.scale, self.threshold, self.temporal = method, scale, threshold, temporal
        # Several agents can share one queue (like one pager for the whole ward).
        self.queue = queue if queue is not None else AlarmQueue()
        self.patient = patient
        self.history = []          # every (rr, spo2, hr) seen so far
        self.high_run = 0          # high scores in a row
        self.low_run = 0           # low (recovered) scores in a row
        self.open_since = None     # start minute of the open episode, or None if no alarm
        self.episodes = []         # finished (start, end) episodes
        self.feat = None
        self.result = None

    def observe(self, rr, spo2, hr):
        """Take in one minute of readings (NaN if missing), update the memory, and report back."""
        # Add the new minute and rescore the whole history so far.
        self.history.append((rr, spo2, hr))
        minute = len(self.history) - 1
        frame = pd.DataFrame(self.history, columns=CHANNELS, dtype=float)
        frame.insert(0, 'minute', np.arange(len(frame)))
        self.feat = features(frame)
        self.result = infer(self.feat, self.method, self.scale, self.temporal)
        score = self.result.score[minute]
        override = bool(self.result.override[minute])
        safe = recovery_score(self.result)[minute]

        # Update the streak counters (NaN compares as False, so a gap resets them).
        self.high_run = self.high_run + 1 if score >= self.threshold else 0
        self.low_run = self.low_run + 1 if safe < self.threshold - CONFIG['recovery_margin'] else 0
        # Same open/close rules as `episodes`, just done one minute at a time.
        opened = False
        if self.open_since is None:
            if override or self.high_run >= CONFIG['persistence']:
                self.open_since = minute
                self.queue.trigger(minute, self.patient)
                opened = True
        elif self.low_run >= CONFIG['recovery_samples']:
            self.episodes.append((self.open_since, minute))
            self.open_since = None
        return Step(minute, float(score), override, str(self.result.reason[minute]),
                    self.open_since is not None, opened)

    def all_episodes(self):
        """All the finished episodes, plus the open one (if any), which counts as ending after the last minute."""
        if self.open_since is None:
            return list(self.episodes)
        return self.episodes + [(self.open_since, len(self.history))]
