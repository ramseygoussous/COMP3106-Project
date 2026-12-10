# Verification

Run python -m unittest discover -s tests -v from Code after installing requirements. test_agent.py covers causal scoring, frozen medians, invalid initialization, available-channel overrides, missing-sample persistence, recovery and re-arming, acknowledgment, matching, centroid calculation, stream-versus-batch agreement, cross-replay acknowledgment timing and severity-preserving duration changes.

The automated tests do not cover the Tk window itself. To check it by hand, run src/demo.py, replay CASE-10 and CASE-11 with detector B3, and confirm that the queued notification stays visible and audible until Acknowledge is pressed.
