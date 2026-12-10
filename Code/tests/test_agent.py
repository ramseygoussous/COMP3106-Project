"""Unit tests for the agent's features, fuzzy rules, alarm episodes and acknowledgment."""
import json
import sys
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from agent import (ROOT, CONFIG, OUTPUT, SETS, RULES, RULE_LEVEL, LEVELS, AlarmQueue, MonitoringAgent,
                   alarm_episodes, centroid_score, episodes, features, infer, membership)
from evaluate import match, select
from stress import replay as stress_replay, sample_patient


def replay(rows):
    """Frame from a list of (rr, spo2, hr) rows, with a 0.1 alternating jitter so
    constant test values are not flagged as a frozen sensor."""
    frame = pd.DataFrame(rows, columns=['rr_bpm', 'spo2_pct', 'hr_bpm'], dtype=float)
    frame += (np.arange(len(frame)) % 2 * 0.1)[:, None]
    frame.insert(0, 'minute', np.arange(len(frame)))
    return frame


class AgentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = pd.read_csv(ROOT / 'data/challenge-cases/observations.csv')
        cls.frozen = json.loads((ROOT / 'configs/frozen.json').read_text())

    def frame(self, i):
        return self.data[self.data.patient_id == f'CASE-{i:02}'].reset_index(drop=True)

    # --- features -------------------------------------------------------------
    def test_causality(self):
        """A score at minute t must not change when later minutes are removed."""
        f = self.frame(2)
        for n in (10, 30, 45, 65, 87):
            full = infer(features(f), 'B3')[0][:n]
            np.testing.assert_allclose(full, infer(features(f.iloc[:n]), 'B3')[0], equal_nan=True)
        np.testing.assert_allclose(features(f).reference, [16, 98, 72], atol=0.3)

    def test_fallback(self):
        """A failed baseline leaves only absolute overrides for B3."""
        for case, minute in ((8, 60), (9, 55)):
            feat = features(self.frame(case))
            self.assertFalse(feat.stable)
            result = infer(feat, 'B3')
            self.assertTrue(np.isnan(result.score[40]))
            self.assertTrue(result.override[minute])
            # B1 and B2 do not use the personal baseline, so they keep scoring.
            self.assertTrue(np.isfinite(infer(feat, 'B2').score[40]))

    def test_stale_reading_is_unavailable(self):
        """CASE-05 repeats one SpO2 value from minute 70; after 5 minutes it is unavailable."""
        feat = features(self.frame(5))
        limit = CONFIG['stale_minutes']
        self.assertFalse(feat.stale[:68].any())
        self.assertTrue(feat.stale[70 + limit:90, 1].all())
        self.assertTrue(np.isnan(feat.data[80, 1]))
        self.assertEqual(infer(feat, 'B3').reason[80], 'reading unavailable')
        # Jittered plateaus in the other cases are never mistaken for a frozen sensor.
        for case in (1, 2, 3, 6, 7, 10, 11, 12):
            self.assertFalse(features(self.frame(case)).stale.any(), case)

    # --- fuzzy rules ----------------------------------------------------------
    def test_membership_shapes(self):
        """Triangles peak at b; trapezoids plateau; open shoulders stay at 1."""
        x = np.array([0., 1, 4, 6, 8, 20])
        np.testing.assert_allclose(membership(x, [1, 4, 4, 8]), [0, 0, 1, .5, 0, 0])
        np.testing.assert_allclose(membership(x, [4, 8, None, None]), [0, 0, 0, .5, 1, 1])
        np.testing.assert_allclose(membership(x, [None, None, 1, 4]), [1, 1, 0, 0, 0, 0])

    def test_centroid_matches_skfuzzy(self):
        """The vectorised centroid equals scikit-fuzzy's centroid for random firing strengths."""
        from skfuzzy import defuzz
        rng = np.random.default_rng(1)
        strengths = rng.random((len(RULES), 50))
        ours = centroid_score(strengths)
        for t in range(50):
            heights = [strengths[RULE_LEVEL == i, t].max() for i in range(len(LEVELS))]
            surface = np.max([np.minimum(h, s) for h, s in zip(heights, SETS)], axis=0)
            self.assertAlmostEqual(ours[t], defuzz(OUTPUT, surface, 'centroid'), places=6)

    def test_every_rule_can_change_the_score(self):
        """No rule is redundant: switching each one off changes the score somewhere."""
        rng = np.random.default_rng(2)
        strengths = rng.random((len(RULES), 400)) ** 3
        base = centroid_score(strengths)
        for i, rule in enumerate(RULES):
            off = strengths.copy()
            off[i] = 0
            self.assertGreater(np.abs(centroid_score(off) - base).max(), 1e-6, rule.name)

    def test_combined_change_scores_higher_than_single(self):
        """A large RR rise with falling SpO2 is high concern; RR rise alone is medium."""
        n = 60
        base = [(16, 99, 75)] * 30
        alone = replay(base + [(24, 99, 75)] * n)
        both = replay(base + [(24, 95, 75)] * n)
        s_alone = infer(features(alone), 'B3').score[50]
        s_both = infer(features(both), 'B3').score[50]
        self.assertAlmostEqual(s_alone, 50, delta=1)    # medium only
        self.assertGreater(s_both, 75)                  # mostly high: above every threshold
        self.assertIn('SpO2 drop', infer(features(both), 'B3').reason[50])

    # --- alarms ---------------------------------------------------------------
    def test_missing_persistence_and_rearming(self):
        s = np.array([70, 70, np.nan, 70, 70, 70, 0, np.nan, 0, 0, 0, 100])
        self.assertEqual(episodes(s, s == 100, 60), [(5, 10), (11, 12)])

    def test_latch_and_ack(self):
        q = AlarmQueue()
        q.trigger(40, 'P')
        self.assertEqual(q.pending, [('P', 40)])
        q.acknowledge(60)
        self.assertFalse(q.pending)
        self.assertEqual(q.log[-1][3], 40)
        self.assertEqual(match([39, 40, 49, 60], [(40, 55), (60, 61)]), {0: 0, 1: 0})

    def test_acknowledgment_keeps_episode_active(self):
        """CASE-11: acknowledging silences the alarm but the concern episode continues."""
        cfg = self.frozen['B3']
        agent = MonitoringAgent('B3', cfg['scale'], cfg['threshold'], patient='CASE-11')
        rows = self.frame(11)[['rr_bpm', 'spo2_pct', 'hr_bpm']].to_numpy()
        acked = False
        for minute, row in enumerate(rows):
            step = agent.observe(*row)
            if agent.queue.pending and not acked:
                agent.queue.acknowledge(minute)
                acked = True
                self.assertTrue(step.episode_active)
            if acked and minute < 86:
                self.assertTrue(step.episode_active, minute)
        self.assertTrue(acked)

    def test_latched_alarm_survives_recovery(self):
        """CASE-10: an unacknowledged alarm stays pending after the readings recover."""
        cfg = self.frozen['B3']
        agent = MonitoringAgent('B3', cfg['scale'], cfg['threshold'], patient='CASE-10')
        for row in self.frame(10)[['rr_bpm', 'spo2_pct', 'hr_bpm']].to_numpy():
            step = agent.observe(*row)
        self.assertFalse(step.episode_active)
        self.assertEqual(len(agent.queue.pending), 1)

    def test_cross_replay_acknowledgment(self):
        with patch('agent.monotonic', side_effect=[100., 101., 105., 110.]):
            queue = AlarmQueue()
            queue.trigger(63, 'CASE-02')
            queue.trigger(32, 'CASE-01')
            queue.acknowledge(30, 'CASE-01')
        previous_ack, current_ack = queue.log[-2:]
        self.assertEqual((previous_ack.patient, previous_ack.onset), ('CASE-02', 63))
        self.assertEqual((current_ack.patient, current_ack.onset), ('CASE-01', 32))
        self.assertEqual((previous_ack.action_patient, previous_ack.action_replay_minute), ('CASE-01', 30))
        self.assertEqual([entry.session_seconds for entry in queue.log], [1., 5., 10., 10.])
        self.assertFalse(queue.pending)

    def test_stress_duration_preserves_severity_and_recovery(self):
        patient = sample_patient(9106000, has_event=True)
        short, short_truth = stress_replay(patient, event_minutes=2)
        long, long_truth = stress_replay(patient, event_minutes=54)
        control, control_truth = stress_replay(sample_patient(9106000, has_event=False))
        start = patient.onset
        self.assertEqual(short_truth, [(start, start + 2)])
        self.assertEqual(long_truth, [(start, start + 54)])
        self.assertEqual(control_truth, [])
        pd.testing.assert_frame_equal(short.iloc[:start + 2], long.iloc[:start + 2])
        pd.testing.assert_frame_equal(short.iloc[start + 2:], control.iloc[start + 2:])
        delta = short.iloc[start:start + 2, 1:].to_numpy() - control.iloc[start:start + 2, 1:].to_numpy()
        np.testing.assert_allclose(delta, np.tile(patient.shift, (2, 1)), atol=0.11)

    def test_step_agent_matches_batch(self):
        """The one-observation-at-a-time agent gives the same episodes as batch scoring."""
        for case in range(1, 13):
            frame = self.frame(case)
            for method in ('B1', 'B2', 'B3'):
                cfg = self.frozen[method]
                agent = MonitoringAgent(method, cfg['scale'], cfg['threshold'])
                for row in frame[['rr_bpm', 'spo2_pct', 'hr_bpm']].to_numpy():
                    agent.observe(*row)
                batch = alarm_episodes(infer(features(frame), method, cfg['scale']), cfg['threshold'])
                self.assertEqual(agent.all_episodes(), batch, (case, method))

    def test_selection_rule(self):
        """Development selection: recall floor, then fewest false alarms, then delay."""
        grid = pd.DataFrame([dict(scale=1.15, threshold=65, recall=.90, false_per_day=0., delay_min=17.5),
                             dict(scale=1.00, threshold=45, recall=1.0, false_per_day=0., delay_min=8.0),
                             dict(scale=1.00, threshold=35, recall=1.0, false_per_day=.5, delay_min=5.0),
                             dict(scale=.85, threshold=75, recall=.50, false_per_day=0., delay_min=30.)])
        self.assertEqual(select(grid), dict(scale=1.0, threshold=45.0))


if __name__ == '__main__':
    unittest.main()
