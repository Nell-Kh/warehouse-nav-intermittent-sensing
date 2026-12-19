"""Exercise the RL-10 figure with both current and legacy curve CSV files."""

import csv
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("diagnostics", [False, True])
def test_learning_curves_accepts_current_and_legacy_rows(tmp_path: Path, diagnostics: bool):
    curves = tmp_path / "curves"
    curves.mkdir()
    for method in ("ppo4", "rppo", "rppo_aux"):
        for seed in range(1, 6):
            rows = []
            for step, stage, k, success, auc in (
                (51200, "stage0", 6, 0.1, None),
                (102400, "ordered", 14, 0.6 if seed < 5 else 0.4, 0.6),
                (125000, "full", 14, 0.8 if seed < 4 else 0.5, 0.7),
            ):
                row = dict(method=method, train_seed=seed, env_steps=step, success_rate=success)
                if diagnostics:
                    row.update(curriculum_stage=stage, curriculum_k=k)
                    if method == "rppo_aux":
                        row.update(aux_auc=auc, aux_loss=0.75)
                rows.append(row)
            with (curves / f"{method}_seed{seed}.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    out = tmp_path / "figure"
    report = tmp_path / "report.md"
    subprocess.run(
        [sys.executable, str(ROOT / "scripts/learning_curves.py"), "--curves", str(curves),
         "--out", str(out), "--report", str(report)],
        cwd=ROOT, check=True, capture_output=True,
    )
    assert (out / "learning_curves.png").stat().st_size > 0
    with (out / "per_run.csv").open(newline="") as stream:
        runs = list(csv.DictReader(stream))
    assert len(runs) == 15
    assert {r["steps_to_threshold"] for r in runs} == {"102400", "not reached"}
    assert {r["steps_to_secondary_threshold"] for r in runs} == {"125000", "not reached"}
    with (out / "paired.csv").open(newline="") as stream:
        paired = list(csv.DictReader(stream))
    assert len(paired) == 5
    assert paired[0]["rppo_aux_steps_to_threshold"] == "102400"
    assert paired[0]["rppo_steps_to_secondary_threshold"] == "125000"
    with (out / "thresholds.csv").open(newline="") as stream:
        thresholds = list(csv.DictReader(stream))
    assert [(r["role"], r["threshold"], r["rppo_aux"]) for r in thresholds] == [
        ("primary", "0.6", "4"), ("secondary", "0.8", "3"),
    ]
    assert "| 60% | primary | 4/5 | 4/5 | 4/5 |" in report.read_text()
    assert "| 80% | secondary | 3/5 | 3/5 | 3/5 |" in report.read_text()
