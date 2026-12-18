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
                (102400, "ordered", 14, 0.4, 0.6),
                (125000, "full", 14, 0.8, 0.7),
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
    subprocess.run(
        [sys.executable, str(ROOT / "scripts/learning_curves.py"), "--curves", str(curves),
         "--out", str(out)],
        cwd=ROOT, check=True, capture_output=True,
    )
    assert (out / "learning_curves.png").stat().st_size > 0
    assert len((out / "per_run.csv").read_text().splitlines()) == 16
    assert len((out / "paired.csv").read_text().splitlines()) == 6
