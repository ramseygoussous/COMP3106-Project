# Evaluation outputs

Start with per_repeat.csv for counts and metrics and mean_sd.csv for mean and sample standard deviation. Each replicate has 100 simulated patient-days. by_scenario.csv pools counts across repeats and separates scenario families.

- development_sweep.csv records parameter selection. held_out_sweep_0/1/2.csv contain the predeclared threshold sweeps for the report figure.
- episodes_0/1/2.csv record alarm starts and detected-event delays at the frozen cutoffs. Pair these with event labels for explanations. paired_timing.csv includes only events both methods detected.
- challenge_results.csv contains observations summarized per case and detector. stress_sweep.csv contains one row per stressor, level, detector and repeat. Each repeat has 60 matched patients, 30 events and 30 simulated patient-days. baseline_failures counts the common input traces failing initialization, including for methods that do not use a personal baseline. The default condition is shared across the four sweeps.

Regenerate with evaluate.py followed by stress.py before rebuilding the report if an input changes. A blank precision or delay means its denominator was zero. Report misses alongside delay.
