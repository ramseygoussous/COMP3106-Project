# Development cohort

100 fictional patients, 720 one-minute observations each. observations.csv supplies detector inputs. patients.csv records scenario, seed and shape. events.csv supplies independent labels, with recovery minute excluded. A missing event row means no injected event.

Use this split to choose thresholds and fuzzy membership width. The procedure and tie-breaks are in ../../src/evaluate.py. After changes, freeze settings before testing. See the [data guide](../README.md) for regeneration.
