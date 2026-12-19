"""Evaluation manifest, CSV completeness and failure recovery (EVAL-8)."""

import json
import subprocess
import sys
from hashlib import sha256
from itertools import product
from pathlib import Path
from types import ModuleType

import pytest

from whnav.env.scenario import Scenario, make_scenario
from whnav.env.scenarios import ScenarioConfig, generate_split
from whnav.eval import experiment
from whnav.eval.experiment import EvaluationRun, checkpoint_runs, reference_runs, run_evaluation
from whnav.eval.results import episode_results_path, read_rows
from whnav.planners.references import FreezeHeuristic, LastSeenAStar


def _manifest(tmp_path: Path, runs: list[tuple[str, int]]) -> tuple[Path, Path]:
    """Create hashed checkpoint fixtures for the supplied run roster."""
    checkpoints = tmp_path / "checkpoints"
    entries = []
    for method, seed in runs:
        filename = f"{method}/seed{seed}.pt"
        file = checkpoints / filename
        file.parent.mkdir(parents=True, exist_ok=True)
        content = f"fixture {method} seed {seed}".encode()
        file.write_bytes(content)
        entries.append(
            dict(method=method, seed=seed, filename=filename, sha256=sha256(content).hexdigest())
        )
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"checkpoints": entries}), encoding="utf-8")
    return manifest, checkpoints


def test_loads_rl9_selected_checkpoint_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Load the exact manifest and selected file layout produced by RL-9's select command."""
    selected = tmp_path / "checkpoints" / "selected"
    selected.mkdir(parents=True)
    entries = []
    for method, seed in product(("ppo4", "rppo", "rppo_aux"), range(1, 6)):
        step = 100_000
        file_name = f"{method}_seed{seed}_step{step}.pt"
        content = f"fixture {method} seed {seed}".encode()
        (selected / file_name).write_bytes(content)
        entries.append(
            {
                "method": method,
                "seed": seed,
                "selected_step": step,
                "val_score": 0.75,
                "file_name": file_name,
                "sha256": sha256(content).hexdigest(),
            }
        )
    manifest = tmp_path / "configs" / "checkpoints_manifest.json"
    manifest.parent.mkdir()
    manifest.write_text(
        json.dumps({"score": "mean_return", "checkpoints": entries}), encoding="utf-8"
    )

    loaded = []
    adapter = ModuleType("whnav.agents.checkpoints")

    def load_controller(path: Path, *, threads: int) -> _PolicyFixture:
        assert threads == 1
        loaded.append(path)
        return _PolicyFixture(path.name.split("_seed", 1)[0])

    adapter.load_controller = load_controller
    monkeypatch.setitem(sys.modules, adapter.__name__, adapter)
    runs = checkpoint_runs(manifest, selected, require_complete=True)

    assert len(runs) == 15
    for run, entry in zip(runs, entries, strict=True):
        assert (run.method, run.seed, run.checkpoint) == (
            entry["method"],
            entry["seed"],
            entry["file_name"],
        )
        assert run.factory().name == entry["method"]
    assert loaded == [selected / entry["file_name"] for entry in entries]


@pytest.fixture
def scenarios() -> list[Scenario]:
    """Give the runner two episodes with the original IDs preserved in CSVs."""
    return [
        make_scenario(["....."], (0, 0), (0, 4), split="val", scenario_id=tag)
        for tag in ("002", "001")
    ]


class _PolicyFixture(LastSeenAStar):
    """Small controller for exercising the RL-5 adapter without trained weights."""

    def __init__(self, method: str) -> None:
        super().__init__()
        self.name = method


def test_full_roster_writes_nineteen_complete_run_csvs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    methods = ("ppo4", "rppo", "rppo_aux")
    manifest, checkpoints = _manifest(tmp_path, list(product(methods, range(1, 6))))
    adapter = ModuleType("whnav.agents.checkpoints")
    adapter.load_controller = lambda path, *, threads: _PolicyFixture(path.parent.name)
    monkeypatch.setitem(sys.modules, adapter.__name__, adapter)
    learned = checkpoint_runs(manifest, checkpoints, require_complete=True)
    assert len(learned) == 15
    scenarios = generate_split(ScenarioConfig.load(), "val")[:2]
    results = tmp_path / "results"
    assert (
        run_evaluation(scenarios, reference_runs() + learned, split="val", results_dir=results)
        == 38
    )

    files = list((results / "val").glob("*.csv"))
    assert len(files) == 19
    for file in files:
        frame = read_rows(file)
        assert frame["scenario_id"].tolist() == [scenario.scenario_id for scenario in scenarios]
        assert frame["split"].eq("val").all()
    ppo = read_rows(episode_results_path("val", "ppo4", 5, root=results))
    assert ppo.train_seed.eq(5).all()
    assert ppo.checkpoint.eq("ppo4/seed5.pt").all()


def test_manifest_rejects_incomplete_final_roster_duplicate_runs_and_bad_hash(
    tmp_path: Path,
) -> None:
    manifest, checkpoints = _manifest(tmp_path, [("ppo4", 1)])
    assert len(checkpoint_runs(manifest, checkpoints, require_complete=False)) == 1
    with pytest.raises(ValueError, match="requires all 15 learned checkpoints"):
        checkpoint_runs(manifest, checkpoints, require_complete=True)

    (checkpoints / "ppo4/seed1.pt").write_bytes(b"changed checkpoint")
    with pytest.raises(ValueError, match="checkpoint SHA-256 mismatch"):
        checkpoint_runs(manifest, checkpoints, require_complete=False)

    manifest, checkpoints = _manifest(tmp_path, [("ppo4", 1), ("ppo4", 1)])
    with pytest.raises(ValueError, match="duplicate checkpoint"):
        checkpoint_runs(manifest, checkpoints, require_complete=False)


def test_missing_scenario_does_not_publish_a_partial_batch(
    tmp_path: Path, scenarios: list[Scenario], monkeypatch: pytest.MonkeyPatch
) -> None:
    planned = [EvaluationRun(cls.name, -1, cls) for cls in (LastSeenAStar, FreezeHeuristic)]
    evaluate = experiment.evaluate

    def short_run(factory, scenarios, **settings):
        rows = evaluate(factory, scenarios, **settings)
        return rows[:-1] if settings["method"] == "freeze" else rows

    monkeypatch.setattr(experiment, "evaluate", short_run)
    with pytest.raises(ValueError, match="each locked scenario exactly once"):
        run_evaluation(scenarios, planned, split="val", results_dir=tmp_path)
    assert not list(tmp_path.iterdir())


def test_failed_rerun_restores_preexisting_results(
    tmp_path: Path, scenarios: list[Scenario], monkeypatch: pytest.MonkeyPatch
) -> None:
    planned = [EvaluationRun(cls.name, -1, cls) for cls in (LastSeenAStar, FreezeHeuristic)]
    assert run_evaluation(scenarios, planned, split="val", results_dir=tmp_path) == 4
    destination = tmp_path / "val"
    previous = {file.name: file.read_bytes() for file in destination.glob("*.csv")}
    replace = Path.replace

    def reject_second_publish(source: Path, target: Path) -> Path:
        if target.parent == destination and target.name == "lastseen_seed-1.csv":
            raise OSError("simulated publish failure")
        return replace(source, target)

    monkeypatch.setattr(Path, "replace", reject_second_publish)
    with pytest.raises(OSError, match="simulated publish failure"):
        run_evaluation(scenarios, planned, split="val", results_dir=tmp_path)
    assert {file.name: file.read_bytes() for file in destination.glob("*.csv")} == previous
    assert list(tmp_path.iterdir()) == [destination]


def test_test_split_rejects_missing_manifest_and_partial_mode(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    command = [
        sys.executable,
        str(root / "scripts/evaluate.py"),
        "--split",
        "test",
        "--results",
        str(tmp_path),
    ]
    cases = (
        (["--manifest", str(tmp_path / "missing.json")], "checkpoint manifest missing"),
        (["--references-only"], "test is reserved for the full evaluation"),
    )
    for flags, message in cases:
        result = subprocess.run(
            command + flags, cwd=root, capture_output=True, text=True, check=False
        )
        assert result.returncode == 2
        assert message in result.stderr
    assert not list(tmp_path.iterdir())
