# Synthetic replay data

Run `python src/generate_data.py` from Code to regenerate the two splits with fixed seeds. Use `--output PATH` to write a separate copy. Regeneration replaces the three generated CSVs in each split.

Feed only observations.csv to the replay. Rows give the patient ID, elapsed minute (0 through 719), respiratory rate in breaths/min, oxygen saturation in percent, and heart rate in beats/min. Blank cells are missing observations. Use minutes 0 through 29 for the proposal's per-channel median initialization. The detector calculates its own reference.

Use patients.csv for scenario-level analysis and events.csv for evaluation. Each event interval includes its onset and excludes its recovery minute. A patient absent from events.csv has no injected deterioration. Brief transient disturbances are intentional negative examples. Labels come from the generator schedule. Event timing, synthetic ranges, noise levels and scenario frequencies are simulation design choices.

Tune on development. Reserve held-out for the final comparison. It uses separate IDs and seeds and includes a two-stage rise in some gradual events. The challenge-cases directory contains the 12 separately hand-written cases and their notes. Run python src/challenges.py from Code to regenerate them.

