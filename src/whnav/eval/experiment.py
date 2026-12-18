"""Plan evaluation runs and publish complete episode results (EVAL-8)."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from itertools import product
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory

from whnav.env.scenario import Scenario
from whnav.env.scenarios import sha256_file
from whnav.eval.controller import METHODS, Controller
from whnav.eval.results import episode_results_path, write_rows
from whnav.eval.runner import evaluate
from whnav.planners.motion_planner import MotionPredictingPlanner, load_motion_planner_config
from whnav.planners.references import FreezeHeuristic, LastSeenAStar, PrivilegedAStar
from whnav.planners.tracker import load_tracker_config

_LEARNED_METHODS = ("ppo4", "rppo", "rppo_aux")
_TRAINING_SEEDS = range(1, 6)
_FINAL_RUNS = tuple(product(_LEARNED_METHODS, _TRAINING_SEEDS))


@dataclass(frozen=True)
class EvaluationRun:
    """One controller instance per process, identified by method and training seed."""

    method: str
    seed: int
    factory: Callable[[], Controller]
    checkpoint: str | None = None


def reference_runs() -> list[EvaluationRun]:
    """Return the four deterministic methods, each with one run."""
    planner = partial(
        MotionPredictingPlanner,
        load_motion_planner_config("configs/motion_planner.json"),
        load_tracker_config("configs/planner_tracker.json"),
    )
    return [
        EvaluationRun(LastSeenAStar.name, -1, LastSeenAStar),
        EvaluationRun(PrivilegedAStar.name, -1, PrivilegedAStar),
        EvaluationRun(FreezeHeuristic.name, -1, FreezeHeuristic),
        EvaluationRun(MotionPredictingPlanner.name, -1, planner),
    ]


def _load_policy(path: Path, method: str) -> Controller:
    """Load an RL-5 controller in its worker and verify the declared method."""
    from whnav.agents.checkpoints import load_controller

    controller = load_controller(path, threads=1)
    if controller.name != method or controller.privileged:
        raise ValueError(f"{path} must load a non-privileged {method} controller")
    return controller


def checkpoint_runs(
    manifest: Path, checkpoint_dir: Path, *, require_complete: bool
) -> list[EvaluationRun]:
    """Verify the RL-9 run roster and checkpoint hashes before starting evaluation."""
    if not manifest.is_file():
        raise FileNotFoundError(f"checkpoint manifest missing at {manifest}. Obtain it from RL-9.")
    raw = json.loads(manifest.read_text(encoding="utf-8"))
    entries = raw.get("checkpoints") if isinstance(raw, dict) else raw
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"{manifest} must contain a nonempty list of checkpoints")

    files: dict[tuple[str, int], tuple[str, str]] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("each checkpoint entry must be an object")
        method, seed = entry.get("method"), entry.get("seed")
        filename, digest = entry.get("file_name", entry.get("filename")), entry.get("sha256")
        if method not in _LEARNED_METHODS or type(seed) is not int or seed not in _TRAINING_SEEDS:
            raise ValueError(f"invalid learned run {method!r} with seed {seed!r}")
        if (method, seed) in files:
            raise ValueError(f"duplicate checkpoint for {method} seed {seed}")
        if not isinstance(filename, str) or not filename or not isinstance(digest, str):
            raise ValueError(f"{method} seed {seed} requires a filename and SHA-256")
        relative = Path(filename)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(
                f"checkpoint filename must be relative to {checkpoint_dir}: {filename}"
            )
        files[method, seed] = (relative.as_posix(), digest.lower())

    if require_complete and (missing := set(_FINAL_RUNS) - files.keys()):
        detail = ", ".join(f"{method} seed {seed}" for method, seed in sorted(missing))
        raise ValueError(f"test evaluation requires all 15 learned checkpoints. Missing {detail}.")

    runs = []
    for method, seed in _FINAL_RUNS:
        if (method, seed) not in files:
            continue
        filename, expected = files[method, seed]
        path = checkpoint_dir / filename
        actual = sha256_file(path)
        if actual != expected:
            raise ValueError(
                f"checkpoint SHA-256 mismatch for {path}: expected {expected}, got {actual}"
            )
        runs.append(EvaluationRun(method, seed, partial(_load_policy, path, method), filename))
    return runs


def run_evaluation(
    scenarios: Sequence[Scenario],
    runs: Sequence[EvaluationRun],
    *,
    split: str,
    results_dir: Path,
    n_jobs: int = 1,
) -> int:
    """Evaluate each run on exactly the same scenarios and publish validated result CSVs."""
    expected_ids = [scenario.scenario_id for scenario in scenarios]
    if not expected_ids or len(set(expected_ids)) != len(expected_ids):
        raise ValueError("evaluation requires a nonempty scenario split with unique IDs")
    if any(scenario.split != split for scenario in scenarios):
        raise ValueError(f"every scenario must belong to the requested {split!r} split")
    if not runs or len({(run.method, run.seed) for run in runs}) != len(runs):
        raise ValueError("evaluation requires a nonempty roster with unique method and seed pairs")
    if n_jobs < 1:
        raise ValueError("n_jobs must be at least 1")

    results_dir.mkdir(parents=True, exist_ok=True)
    lock = results_dir / f".{split}.lock"
    try:
        lock.mkdir()
    except FileExistsError as error:
        raise ValueError(f"an evaluation is already using {results_dir / split}") from error

    try:
        destination = results_dir / split
        planned = {episode_results_path(split, run.method, run.seed).name for run in runs}
        existing = {
            path.name for method in METHODS for path in destination.glob(f"{method}_seed*.csv")
        }
        if extra := existing - planned:
            raise ValueError(
                f"{destination} contains other run CSVs ({', '.join(sorted(extra))}). "
                "Use another --results root."
            )

        with TemporaryDirectory(dir=results_dir, prefix=f".{split}-evaluation-") as scratch:
            stage_root = Path(scratch)
            for run in runs:
                rows = evaluate(
                    run.factory,
                    scenarios,
                    method=run.method,
                    train_seed=run.seed,
                    checkpoint=run.checkpoint,
                    n_jobs=n_jobs,
                )
                if [row.scenario_id for row in rows] != expected_ids:
                    raise ValueError(
                        f"{run.method} seed {run.seed} must cover each locked scenario exactly once"
                    )
                metadata = (split, run.method, run.seed, run.checkpoint)
                if any(
                    (row.split, row.method, row.train_seed, row.checkpoint) != metadata
                    for row in rows
                ):
                    raise ValueError(f"inconsistent metadata for {run.method} seed {run.seed}")
                write_rows(rows, episode_results_path(split, run.method, run.seed, root=stage_root))
                print(f"{run.method} seed {run.seed} completed {len(rows)} episodes", flush=True)
            _publish_csvs(stage_root / split, destination)
    finally:
        lock.rmdir()
    return len(runs) * len(scenarios)


def _publish_csvs(staged: Path, destination: Path) -> None:
    """Publish a complete batch and preserve prior CSVs if replacing a file fails."""
    if not destination.exists():
        staged.rename(destination)
        return

    files = sorted(staged.glob("*.csv"))
    backup = staged.parent / "previous"
    backup.mkdir()
    for path in files:
        previous = destination / path.name
        if previous.exists():
            copy2(previous, backup / path.name)

    published = []
    try:
        for path in files:
            published.append(path.replace(destination / path.name))
    except OSError:
        for path in reversed(published):
            previous = backup / path.name
            if previous.exists():
                previous.replace(path)
            else:
                path.unlink()
        raise
