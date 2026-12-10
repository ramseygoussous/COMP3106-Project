# Twelve hand-authored challenge cases

Open [notes.csv](notes.csv) first. Each note gives a case ID, a title and a behavior to inspect. observations.csv has 120 one-minute readings per case. events.csv contains the independent event intervals. Inspect [challenge outcomes](../../results/challenge_results.csv) to find the corresponding detector outputs.

| ID | Behavior to inspect |
|---|---|
| 01 | Stable but unusual reference |
| 02 | Gradual simultaneous RR rise and oxygen drop |
| 03 | Abrupt low RR override |
| 04 | Two-minute artifact and persistence |
| 05 | Oxygen dropout followed by a frozen sensor |
| 06 | Oxygen-only deterioration |
| 07 | Isolated heart-rate rise |
| 08 | Unstable initialization and fallback |
| 09 | Incomplete initialization and fallback |
| 10 | Recovery before manual acknowledgment |
| 11 | Acknowledgment during worsening |
| 12 | Recovery, re-arming and a second event |

Edit the independent anchors and notes in ../../src/challenges.py and regenerate from that source. Keep these cases separate from tuning. For staff actions, use the live controls. The events table labels physiology only.
