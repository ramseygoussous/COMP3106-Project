# Detector settings

design.json holds the population reference, absolute overrides, required baseline coverage and stability, persistence and recovery rules, and development search grid. The absolute limits are simulation assumptions. Input membership breakpoints are in design.json under terms. Feature definitions, the rule base and output membership sets are in ../src/agent.py.

frozen.json is evaluation output. It records the selected threshold and membership scale per detector. The dashboard and stress suite consume it. Change the design only for a documented reason, tune on development and regenerate frozen.json via evaluate.py. Treat the current held-out results as already viewed.
