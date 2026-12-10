"""Live replay dashboard. The agent sees one observation per step; labels are never shown to it.

Run from the Code folder:  python src/demo.py
"""
import json
import tkinter as tk
from tkinter import ttk

import numpy as np
import pandas as pd

from agent import ROOT, CONFIG, CHANNELS, RULES, MonitoringAgent, AlarmQueue, describe_rule, membership

DATASETS = {'Challenge cases': ROOT / 'data/challenge-cases',
            'Held-out (repeat 0)': ROOT / 'data/held-out'}
SPEEDS = {'1x': 300, '3x': 100, '10x': 30}
COLOURS = {'line': '#17536d', 'baseline': '#2e8b57', 'limit': '#b22222', 'threshold': '#ad5b15',
           'episode': '#fde2c8', 'alarm': '#c0392b', 'grid': '#e3e3e3'}


class Dashboard:
    def __init__(self, window):
        self.window = window
        window.title('COMP 3106 | Respiratory monitoring agent (simulated data)')
        window.geometry('1180x820')
        self.frozen = json.loads((ROOT / 'configs/frozen.json').read_text())
        self.queue = AlarmQueue()          # one simulated on-call queue for the whole session
        self.timer = None
        self.playing = False
        self.flash = False

        bar = ttk.Frame(window, padding=(10, 8)); bar.pack(fill='x')
        self.dataset = tk.StringVar(value='Challenge cases')
        self.pid = tk.StringVar()
        self.method = tk.StringVar(value='B3')
        self.speed = tk.StringVar(value='3x')
        self.audio = tk.BooleanVar(value=True)
        ttk.Label(bar, text='Data').pack(side='left')
        box = ttk.Combobox(bar, textvariable=self.dataset, values=list(DATASETS), state='readonly', width=18)
        box.pack(side='left', padx=4); box.bind('<<ComboboxSelected>>', lambda _: self.load_dataset())
        ttk.Label(bar, text='Patient').pack(side='left')
        self.picker = ttk.Combobox(bar, textvariable=self.pid, state='readonly', width=10)
        self.picker.pack(side='left', padx=4); self.picker.bind('<<ComboboxSelected>>', lambda _: self.reset())
        ttk.Label(bar, text='Detector').pack(side='left')
        det = ttk.Combobox(bar, textvariable=self.method, values=['B1', 'B2', 'B3'], state='readonly', width=4)
        det.pack(side='left', padx=4); det.bind('<<ComboboxSelected>>', lambda _: self.reset())
        ttk.Label(bar, text='Speed').pack(side='left')
        ttk.Combobox(bar, textvariable=self.speed, values=list(SPEEDS), state='readonly', width=4).pack(side='left', padx=4)
        for name, fn in [('Play / pause', self.toggle), ('Step', self.step), ('+30 min', self.skip),
                         ('Restart', self.reset), ('Acknowledge', self.ack)]:
            ttk.Button(bar, text=name, command=fn).pack(side='left', padx=2)
        ttk.Checkbutton(bar, text='Sound', variable=self.audio).pack(side='left', padx=4)

        self.banner = tk.Label(window, text='', font=('Segoe UI', 13, 'bold'), fg='white', bg='#f0f0f0', pady=4)
        self.banner.pack(fill='x', padx=10)
        self.status = tk.StringVar()
        ttk.Label(window, textvariable=self.status, justify='left', padding=(10, 4),
                  font=('Consolas', 11)).pack(anchor='w')

        middle = ttk.Frame(window); middle.pack(fill='both', expand=True, padx=10)
        self.plot = tk.Canvas(middle, width=700, height=430, bg='white', highlightthickness=0)
        self.plot.pack(side='left', fill='both', expand=True)
        right = ttk.Frame(middle, padding=(8, 0)); right.pack(side='left', fill='y')
        ttk.Label(right, text='Rules firing now (strength 0-1)', font=('Segoe UI', 10, 'bold')).pack(anchor='w')
        self.rules = ttk.Treeview(right, columns=('then', 'strength'), height=9)
        self.rules.heading('#0', text='Rule'); self.rules.heading('then', text='Then'); self.rules.heading('strength', text='Strength')
        self.rules.column('#0', width=250); self.rules.column('then', width=65); self.rules.column('strength', width=70)
        self.rules.pack(anchor='w'); self.rules.bind('<<TreeviewSelect>>', self.show_rule)
        self.rule_text = tk.StringVar(value='Select a rule to see it in full.')
        ttk.Label(right, textvariable=self.rule_text, wraplength=390, justify='left', padding=(0, 4)).pack(anchor='w')
        ttk.Label(right, text='Inputs and fuzzy terms', font=('Segoe UI', 10, 'bold')).pack(anchor='w')
        self.terms = tk.StringVar()
        ttk.Label(right, textvariable=self.terms, justify='left', font=('Consolas', 9)).pack(anchor='w')

        ttk.Label(window, text='Simulated on-call queue and acknowledgment log', padding=(10, 4)).pack(anchor='w')
        self.log = tk.Listbox(window, height=6, font=('Consolas', 10))
        self.log.pack(fill='x', padx=10, pady=(0, 8))
        self.load_dataset()
        self.bell_cycle()

    # --- replay control -------------------------------------------------------
    def load_dataset(self):
        self.obs = pd.read_csv(DATASETS[self.dataset.get()] / 'observations.csv')
        ids = list(self.obs.patient_id.unique())
        self.picker['values'] = ids
        self.pid.set('CASE-02' if 'CASE-02' in ids else ids[0])
        self.reset()

    def reset(self):
        """Restart the selected replay. Pending notifications from earlier replays stay latched."""
        self.playing = False
        if self.timer is not None:
            self.window.after_cancel(self.timer); self.timer = None
        self.frame = self.obs[self.obs.patient_id == self.pid.get()].reset_index(drop=True)
        cfg = self.frozen[self.method.get()]
        self.agent = MonitoringAgent(self.method.get(), cfg['scale'], cfg['threshold'],
                                     queue=self.queue, patient=self.pid.get())
        self.steps = []
        self.step()

    def step(self):
        minute = len(self.steps)
        if minute >= len(self.frame):
            self.playing = False
            return
        self.steps.append(self.agent.observe(*self.frame.loc[minute, CHANNELS].to_numpy(dtype=float)))
        self.draw()

    def skip(self):
        for _ in range(30):
            if len(self.steps) < len(self.frame):
                self.steps.append(self.agent.observe(*self.frame.loc[len(self.steps), CHANNELS].to_numpy(dtype=float)))
        self.draw()

    def tick(self):
        self.timer = None
        if self.playing:
            self.step()
            if self.playing:
                self.timer = self.window.after(SPEEDS[self.speed.get()], self.tick)

    def toggle(self):
        self.playing = not self.playing
        if self.playing and self.timer is None:
            self.tick()

    def ack(self):
        self.queue.acknowledge(len(self.steps) - 1, self.pid.get())
        self.draw()

    def bell_cycle(self):
        """While anything is pending: ring (if sound is on) and flash the banner."""
        if self.queue.pending:
            self.flash = not self.flash
            if self.audio.get():
                self.window.bell()
        else:
            self.flash = False
        self.update_banner()
        self.window.after(800, self.bell_cycle)

    def update_banner(self):
        if self.queue.pending:
            who = ', '.join(f'{p} @ min {m}' for p, m in self.queue.pending)
            self.banner.config(text=f'ALARM LATCHED - Acknowledge clears all pending alerts   ({who})',
                               bg=COLOURS['alarm'] if self.flash else '#7b241c')
        else:
            self.banner.config(text='No pending alarms', bg='#5d6d7e')

    # --- drawing --------------------------------------------------------------
    def draw(self):
        t = len(self.steps) - 1
        step = self.steps[-1]
        feat, result = self.agent.feat, self.agent.result
        raw = self.frame.loc[t, CHANNELS].to_numpy(dtype=float)

        def reading(i):
            if feat.stale[t, i]:
                return f'{raw[i]:.1f} STALE'
            return f'{raw[i]:.1f}' if np.isfinite(raw[i]) else 'missing'
        method = self.method.get()
        if t < CONFIG['init_minutes']:
            ref = f'collecting first {CONFIG["init_minutes"]} min'
        elif method == 'B1':
            ref = 'not used (fixed limits)'
        elif method == 'B2':
            ref = 'population ' + ' / '.join(f'{v:g}' for v in CONFIG['population'])
        else:
            ref = (' / '.join(f'{v:.1f}' for v in feat.reference) + '  (frozen)') if feat.stable \
                else 'FAILED stability check - absolute limits only'
        score = 'not scored' if np.isnan(step.score) else f'{step.score:.1f}'
        cfg = self.frozen[method]
        self.status.set(
            f'{self.pid.get()}  {method}  minute {t:3d}   RR {reading(0)}   SpO2 {reading(1)}   HR {reading(2)}\n'
            f'Baseline RR/SpO2/HR: {ref}\n'
            f'Concern score: {score}  (alarm after {CONFIG["persistence"]} in a row >= {cfg["threshold"]:g})   '
            f'Evidence: {step.reason}\n'
            f'Concern episode: {"ACTIVE" if step.episode_active else "inactive"}   '
            f'Pending notifications: {len(self.queue.pending)}')
        self.draw_plots(t, feat, result)
        self.draw_rules(t, result)
        self.log.delete(0, 'end')
        for record in self.queue.log[-200:]:
            self.log.insert('end', f'Session {record.session_seconds:6.1f} s | {record.action} | '
                            f'{record.patient} alarm opened at replay minute {record.onset}')
        self.log.see('end')
        self.update_banner()

    def draw_plots(self, t, feat, result):
        c = self.plot
        c.delete('all')
        width = max(600, c.winfo_width()) - 70
        height = max(400, c.winfo_height())
        n = len(self.frame)
        method = self.method.get()
        lim = CONFIG['absolute']
        reference = None
        if method == 'B3' and feat.stable and t >= CONFIG['init_minutes']:
            reference = feat.reference
        elif method == 'B2':
            reference = CONFIG['population']
        panels = [('RR (breaths/min)', feat.data[:t + 1, 0], (4, 36), [lim['rr_min'], lim['rr_max']], 0),
                  ('SpO2 (%)', feat.data[:t + 1, 1], (80, 100), [lim['spo2_min']], 1),
                  ('HR (beats/min)', feat.data[:t + 1, 2], (40, 140), [lim['hr_max']], 2),
                  ('Concern score', result.score[:t + 1], (0, 100), [], None)]
        band = height / len(panels)

        def x(i):
            return 55 + i * width / max(n - 1, 1)
        for k, (title, values, (lo, hi), limits, channel) in enumerate(panels):
            top, bottom = k * band + 16, (k + 1) * band - 8

            def y(v):
                return bottom - (np.clip(v, lo, hi) - lo) / (hi - lo) * (bottom - top)
            for a, b in self.agent.all_episodes():   # shade concern episodes
                c.create_rectangle(x(a), top, x(min(b, t)), bottom, fill=COLOURS['episode'], width=0)
            c.create_text(55, top - 8, anchor='w', text=title, font=('Segoe UI', 9, 'bold'))
            for v in (lo, hi):
                c.create_text(48, y(v), anchor='e', text=f'{v:g}', font=('Segoe UI', 8))
                c.create_line(55, y(v), 55 + width, y(v), fill=COLOURS['grid'])
            for v in limits:
                c.create_line(55, y(v), 55 + width, y(v), fill=COLOURS['limit'], dash=(2, 3))
            if channel is not None and reference is not None:
                c.create_line(55, y(reference[channel]), 55 + width, y(reference[channel]),
                              fill=COLOURS['baseline'], dash=(6, 3))
            if channel is None:
                thr = self.frozen[method]['threshold']
                c.create_line(55, y(thr), 55 + width, y(thr), fill=COLOURS['threshold'], dash=(5, 4))
                c.create_text(55 + width, y(thr) - 2, anchor='se', text=f'cutoff {thr:g}', fill=COLOURS['threshold'], font=('Segoe UI', 8))
            ok = np.isfinite(values)
            for i in range(1, len(values)):
                if ok[i - 1] and ok[i]:
                    c.create_line(x(i - 1), y(values[i - 1]), x(i), y(values[i]), fill=COLOURS['line'], width=2)
            if channel is not None:   # mark missing or stale minutes under the trace
                for i in np.flatnonzero(~ok):
                    c.create_line(x(i), bottom - 3, x(i), bottom, fill=COLOURS['limit'])
        for a, _ in self.agent.all_episodes():
            c.create_line(x(a), 10, x(a), height - 6, fill=COLOURS['alarm'], width=1)
        c.create_line(x(t), 10, x(t), height - 6, fill='#888888', dash=(1, 2))
        c.create_text(58 + width, height - 4, anchor='se', text=f'minute {t} of {n - 1}', font=('Segoe UI', 8))

    def draw_rules(self, t, result):
        self.rules.delete(*self.rules.get_children())
        self.rule_text.set('')
        if result.strengths.size == 0:
            self.terms.set('B1 uses fixed raw-value limits only (no fuzzy rules).')
            return
        if result.override[t] or not np.isfinite(result.score[t]):
            self.terms.set(f'Fuzzy scoring inactive: {result.reason[t]}.')
            return
        self.rule_text.set('Select a rule to see it in full.')
        strengths = result.strengths[:, t]
        for i in np.argsort(-strengths):
            if strengths[i] >= 0.01:
                self.rules.insert('', 'end', iid=str(i), text=RULES[i].name,
                                  values=(RULES[i].then, f'{strengths[i]:.2f}'))
        lines = []
        for variable, terms in CONFIG['terms'].items():
            value = result.inputs[variable][t]
            if variable == 'rr_trend' and not np.isfinite(value):
                lines.append('rr_trend   unavailable; stable = 1 by convention')
                continue
            # Show the reading in real units; memberships use the scale-adjusted value.
            shown = 'unknown' if not np.isfinite(value) else f'{value * (1 if variable == "spo2_level" else self.agent.scale):+.2f}'
            degrees = []
            for label, points in terms.items():
                d = 0. if not np.isfinite(value) else float(membership(value, points))
                if d >= 0.01:
                    degrees.append(f'{label} {d:.2f}')
            lines.append(f'{variable:<10} {shown:>8}  ' + (', '.join(degrees) or '-'))
        self.terms.set('\n'.join(lines))

    def show_rule(self, _):
        chosen = self.rules.selection()
        if chosen:
            self.rule_text.set(describe_rule(RULES[int(chosen[0])]))


if __name__ == '__main__':
    root = tk.Tk()
    Dashboard(root)
    root.mainloop()
