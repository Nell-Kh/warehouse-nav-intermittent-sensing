# Calibration pilot

Before any method was trained, a pilot on 200 development bases × 4 values of *p* fixed the worker count and outage settings, using only the reference controllers and a perfect-foresight diagnostic that knows the workers' future moves and searches cells × time for a collision-free path (`python scripts/pilot.py`; tables in `docs/pilot/`).

**Worker density.** Perfect foresight solved every episode from 2 to 10 workers and 99.9% at 12, while privileged A\* fell from 91.8% at 2 workers to 48.4% at 12. The original rule (privileged A\* near 90%) picks 2 workers, where all references are near 92% and methods could not differ, so the team chose 4: every scenario stays solvable, and privileged A\* reaches 74.2%, a 26-point gap that prediction can close.

**Outages and rule adherence.** At 4 workers, last-seen A\* stays within 7 points of its no-outage 74% for every *f* and *d* tried, so *d* was spread over what the shortest episode allows (up to 11 at *f* = 0.4) by spacing alone; freeze drops from 74% to 44% at *d* = 8. *p* moves the references by at most 4 points at 4 workers (privileged A\* 37.5% to 58.5% at 12 workers), and the grid {0.5, 0.7, 0.9, 1.0} was kept.
