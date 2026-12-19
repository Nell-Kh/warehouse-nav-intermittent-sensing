"""Generate the EVAL-5 navigation figures and tables from episode CSVs."""

import subprocess
import sys
from itertools import product
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from whnav.eval.controller import METHODS
from whnav.eval.plots import METHOD_COLORS, METHOD_MARKERS, write_navigation_report
from whnav.eval.results import EpisodeResult, episode_results_path, read_rows, write_rows

matplotlib.use("Agg")

_FIGURES = (
    "success_heatmaps",
    "collision_heatmaps",
    "deadline_heatmaps",
    "success_differences",
    "outage_comparison",
    "no_outage_control",
    "overall_outcomes",
)
_TABLES = ("navigation_by_seed", "navigation_overall", "difference_intervals", "difference_by_seed")


@pytest.fixture
def episode_csv(tmp_path: Path) -> Path:
    """Write crossed scenarios with 19 runs and a known positive paired contrast."""
    rows = []
    conditions = [("none", 0), ("scattered", 1), *(("consecutive", d) for d in (2, 4, 8, 11))]
    for index, method in enumerate(METHODS):
        seeds = range(1, 6) if index < 3 else [-1]
        for seed, (pattern, d), p, base in product(
            seeds, conditions, (0.5, 0.7, 0.9, 1.0), range(3)
        ):
            if method == "rppo_aux":
                outcome = "success"
            elif method == "rppo" and d == 2 and p == 0.5:
                outcome = "collision"
            else:
                sample = (index * 2 + seed + base + d + int(p * 10)) % 8
                outcome = "success" if sample < 5 else ("collision" if sample < 7 else "deadline")
            steps = 20 if outcome == "deadline" else 10 + base
            reward = {"success": 1, "collision": -1, "deadline": 0}[outcome]
            rows.append(
                EpisodeResult(
                    method=method,
                    train_seed=seed,
                    checkpoint=None,
                    scenario_id=f"val-{base}-{d}-{p}",
                    split="val",
                    base_id=base,
                    layout_id=base,
                    pattern=pattern,
                    d=d,
                    p=p,
                    f=0.4 if d else 0.0,
                    f_realized=0.4 if d else 0.0,
                    outcome=outcome,
                    steps=steps,
                    episode_return=reward - 0.5 * steps / 20,
                    horizon=20,
                    shortest_path=10,
                    wall_clock_s=0.01,
                )
            )
    path = tmp_path / "synthetic.csv"
    write_rows(rows, path)
    return path


def test_cli_generates_vector_pdf_300_dpi_png_and_tables(episode_csv: Path, tmp_path: Path) -> None:
    report = tmp_path / "report"
    root = Path(__file__).resolve().parents[1]
    subprocess.run(
        [
            sys.executable,
            str(root / "scripts/make_figures.py"),
            "--results",
            str(episode_csv),
            "--split",
            "val",
            "--out",
            str(report),
            "--n-boot",
            "400",
        ],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    expected = {f"{figure}.{ext}" for figure in _FIGURES for ext in ("pdf", "png")}
    expected.update(f"{table}.csv" for table in _TABLES)
    assert {file.name for file in report.iterdir()} == expected
    for stem in _FIGURES:
        pdf = (report / f"{stem}.pdf").read_bytes()
        assert pdf.startswith(b"%PDF") and b"/Subtype /Image" not in pdf
        assert b"/CreationDate" not in pdf
        with Image.open(report / f"{stem}.png") as png:
            assert png.info["dpi"] == pytest.approx((300, 300), abs=0.05)

    overall = pd.read_csv(report / "navigation_overall.csv")
    assert list(overall["method"]) == list(METHODS)
    assert sum(overall["n_episodes"]) == 19 * 3 * 6 * 4
    rates = overall[["success_rate", "collision_rate", "deadline_rate"]]
    np.testing.assert_allclose(rates.sum(axis=1), 1)
    assert overall.set_index("method").at["rppo_aux", "steps_to_goal"] == 11

    estimates = pd.read_csv(report / "difference_intervals.csv")
    assert len(estimates) == 3 * 4 * 4
    paired = estimates.query(
        "method == 'rppo_aux' and reference == 'rppo' and d == 2 and p == 0.5"
    ).iloc[0]
    assert paired[["difference", "ci_low", "ci_high"]].astype(float).tolist() == pytest.approx(
        [1, 1, 1]
    )
    assert paired["excludes_zero"]
    best = estimates.loc[estimates["reference"].eq("planner")]
    assert best["method"].eq("rppo_aux").all()
    np.testing.assert_allclose(best["alpha"], 0.05 / 3)

    seeds = pd.read_csv(report / "difference_by_seed.csv")
    paired_seeds = seeds.query(
        "method == 'rppo_aux' and reference == 'rppo' and seed_method == 'rppo_aux' "
        "and d == 2 and p == 0.5"
    )
    assert paired_seeds["train_seed"].tolist() == [1, 2, 3, 4, 5]
    assert paired_seeds["seed_difference"].eq(1).all()


def test_reference_only_dry_run_still_writes_every_figure(
    episode_csv: Path, tmp_path: Path
) -> None:
    episodes = read_rows(episode_csv)
    references = episodes.loc[episodes["train_seed"].eq(-1)]
    destination = tmp_path / "references"
    results = tmp_path / "results"
    (results / "val").mkdir(parents=True)
    for method, rows in references.groupby("method"):
        rows.to_csv(episode_results_path("val", method, root=results), index=False)
    (results / "val" / "navigation_by_seed.csv").write_text("summary\n1\n", encoding="utf-8")
    root = Path(__file__).resolve().parents[1]
    subprocess.run(
        [
            sys.executable,
            str(root / "scripts/make_figures.py"),
            "--results",
            str(results),
            "--split",
            "val",
            "--out",
            str(destination),
            "--n-boot",
            "1",
        ],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    assert len(list(destination.iterdir())) == 18
    assert pd.read_csv(destination / "difference_intervals.csv").empty
    assert set(pd.read_csv(destination / "navigation_overall.csv")["method"]) == set(METHODS[3:])


def test_figures_reject_unmatched_outage_fractions(episode_csv: Path, tmp_path: Path) -> None:
    episodes = read_rows(episode_csv)
    episodes.loc[episodes["pattern"].eq("scattered"), "f"] = 0.3
    with pytest.raises(ValueError, match="share one expected missing fraction"):
        write_navigation_report(episodes, tmp_path / "mismatched", n_boot=1)


def test_figures_reject_duplicate_episode_keys(episode_csv: Path, tmp_path: Path) -> None:
    episodes = read_rows(episode_csv)
    with pytest.raises(ValueError, match="identify exactly one episode"):
        write_navigation_report(pd.concat([episodes, episodes.iloc[:1]]), tmp_path, n_boot=1)


def test_method_styles_are_consistent_and_distinct() -> None:
    for styles in (METHOD_COLORS, METHOD_MARKERS):
        assert tuple(styles) == METHODS
        assert len(set(styles.values())) == len(METHODS)
