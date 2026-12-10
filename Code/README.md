# Respiratory monitoring agent

This model-based agent reads three simulated vital signs each minute, grades concern with 15 Mamdani fuzzy rules, and sends alarms to a local on-call queue. The comparison uses fixed raw-value limits (B1), fuzzy rules with a population reference (B2), a personal reference (B3), and B3 with the RR slope disabled.

## Install and run on Windows

Run these commands from this Code directory in PowerShell. The project was tested with Python 3.14 and Tk 8.6.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -B src/demo.py
```

The bundled data and frozen settings are sufficient for the dashboard. Choose a patient and detector, press Play or Step, and select a firing rule to see its conditions. Acknowledge clears the shared pending queue. Recovery and re-arming depend on the readings. Missing and stale samples appear as gaps. When RR history is incomplete but current readings are available, the rules use the documented default for slope.

## Reproduce the report

Use the same Python environment throughout. The scripts write their outputs into this project. Patient and event labels are generated independently of the detectors. Each command below can also be run individually with the bundled inputs.

```powershell
$projectPython = '.\.venv\Scripts\python.exe'
& $projectPython -B src/generate_data.py
& $projectPython -B src/challenges.py
& $projectPython -B src/evaluate.py
& $projectPython -B src/stress.py
& $projectPython -B -m unittest discover -s tests -v
```

- **Selection.** On 100 development patients, select settings with event recall of at least 0.90. Minimize false alarms per patient-day, then delay. B3 without slope uses B3's frozen scale and cutoff.
- **Main evaluation.** Each repeat has 200 twelve-hour timelines, 101 events and 100 patient-days. Repeat 0 is stored on disk. Repeats 1 and 2 are regenerated from seed offsets 10,000 and 20,000. Earlier cohorts were viewed during design; the reported cohort bases begin at 8106000 after the design freeze.
- **Scoring.** Each event can credit one alarm opening within its labelled interval. Report misses separately from delay. Paired timing includes events both detectors caught.
- **Supplementary stress study.** Three independent 60-patient cohorts reuse matched noise, event amplitudes, dropout draws and onset times across conditions. The experiment varies noise, missingness, initial RR variability and event duration while keeping the main detector settings fixed.
- **Hand-authored cases.** Twelve replays demonstrate nuisance alarms, overrides, incomplete baselines and the difference between acknowledging an alarm and recovering.

## Implementation map

| File | Purpose |
|---|---|
| [agent.py](src/agent.py) | Five causal features, inference, episodes, notifications and the streaming agent |
| [design.json](configs/design.json) and [frozen.json](configs/frozen.json) | Input memberships, limits, search grid and selected operating points |
| [generate_data.py](src/generate_data.py) and [challenges.py](src/challenges.py) | Main cohorts and authored scenarios |
| [evaluate.py](src/evaluate.py) and [stress.py](src/stress.py) | Development selection, held-out runs, matched stress experiments |
| [demo.py](src/demo.py) | Tk dashboard using the same agent as evaluation |
| [Tests](tests/test_agent.py) and [results guide](results/README.md) | Automated verification and interpretation of saved tables |
