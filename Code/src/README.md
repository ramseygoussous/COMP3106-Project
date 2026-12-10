# Implementation

Start with agent.py. It maps chronological observations to five features, a score, a displayed explanation and concern episodes. The three detector variants share alarm logic. MonitoringAgent processes one observation per minute. AlarmQueue tracks operator acknowledgment separately from recovery and orders notifications on a common elapsed-session clock.

Read generate_data.py and challenges.py for the two independent input sources. evaluate.py tunes on development, freezes settings and produces the results tables. stress.py runs a paired stress study on separate synthetic cohorts. It varies one factor at a time while retaining the same underlying patient. demo.py reuses the core for interactive replay.

For a change to scoring or state transitions, run the [tests](../tests/README.md), inspect a challenge replay and rebuild the evaluation and report. Explain necessary proposal departures in the affected code and report.
