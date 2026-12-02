"""Scenario generator and the four data splits (SPEC §2.8).

A **base** is a layout, a start, a goal, the workers' initial states and the
workers' random seed. A **condition** is a rule adherence ``p`` and an outage
pattern (``none``, ``scattered`` or ``consecutive`` with duration ``d``). A
scenario is a base under one condition.

- train: one base per scenario, each with a random condition;
- dev, val, test: a crossed design, every base under every condition, so the
  cells of the ``d x p`` heatmap are paired (same maps, same workers, and the
  same outage schedule for every ``p``).

Everything is a pure function of the configuration, the split and the base id.
Randomness comes from ``SeedSequence([MASTER_SEED, 2, split_code, base_id])``
with one fixed child per purpose, so changing one setting (say the worker
count) does not shift any other random draw. Layouts use the separate stream
``[MASTER_SEED, 1, layout_id]`` (``layouts.py``).
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

from whnav.env.grid import Cell, GridMap, deadline
from whnav.env.layouts import MASTER_SEED, make_layout
from whnav.env.outages import is_feasible, outage_schedule
from whnav.env.scenario import SPLITS, Scenario
from whnav.env.workers import Heading, WorkerState, legal_headings

SCENARIO_STREAM = 2
SPLIT_CODE = {"train": 1, "dev": 2, "val": 3, "test": 4}
PATTERN_CODE = {"none": 0, "scattered": 1, "consecutive": 2}

# children of a base's SeedSequence, one per purpose
_START_GOAL, _WORKERS, _WORKER_SEED, _OUTAGES, _TRAIN_CONDITION = range(5)
MAX_START_TRIES = 100


@dataclass(frozen=True)
class SplitConfig:
    layout_ids: tuple[int, int]  # half-open range [first, last)
    n_bases: int


@dataclass(frozen=True)
class ScenarioConfig:
    """Everything that determines the generated scenarios (``configs/scenarios.json``)."""

    generator_version: int
    height: int
    width: int
    n_workers: int
    min_distance: int
    worker_exclusion_radius: int
    f: float
    d_grid: tuple[int, ...]
    p_grid: tuple[float, ...]
    train_no_outage_share: float
    splits: dict[str, SplitConfig] = field(hash=False)

    def __post_init__(self) -> None:
        if set(self.splits) != set(SPLITS):
            raise ValueError(f"splits must be exactly {SPLITS}, got {sorted(self.splits)}")
        ranges = sorted(s.layout_ids for s in self.splits.values())
        for (_, a1), (b0, _) in zip(ranges, ranges[1:], strict=False):
            if a1 > b0:
                raise ValueError("layout-id ranges of the splits must not overlap")
        for name, s in self.splits.items():
            first, last = s.layout_ids
            if not 0 <= first < last or s.n_bases < 1:
                raise ValueError(f"split {name}: need 0 <= first < last and n_bases >= 1")
        if self.min_distance < 1 or self.n_workers < 0 or self.worker_exclusion_radius < 0:
            raise ValueError("min_distance >= 1, n_workers >= 0, worker_exclusion_radius >= 0")
        if not self.p_grid or any(not 0.0 <= p <= 1.0 for p in self.p_grid):
            raise ValueError("p_grid must be non-empty with values in [0, 1]")
        if not self.d_grid or any(d < 2 for d in self.d_grid):
            raise ValueError("d_grid must be non-empty with durations >= 2 (d = 1 is scattered)")
        if not 0.0 <= self.train_no_outage_share < 1.0:
            raise ValueError("train_no_outage_share must be in [0, 1)")
        # the shortest episode is T = 2 * min_distance; every condition must fit it
        shortest = deadline(self.min_distance)
        for pattern, d in self.outage_conditions():
            if not is_feasible(shortest, self.f, d):
                raise ValueError(
                    f"{pattern} d={d} is infeasible for the shortest horizon T={shortest} "
                    f"at f={self.f} (SPEC §2.7); raise min_distance or change f, d"
                )

    def outage_conditions(self) -> list[tuple[str, int]]:
        return [("scattered", 1)] + [("consecutive", d) for d in self.d_grid]

    def conditions(self) -> list[tuple[str, int]]:
        """``(pattern, d)`` for every column of the heatmap, the no-outage control first."""
        return [("none", 0), *self.outage_conditions()]

    @classmethod
    def from_dict(cls, data: dict) -> ScenarioConfig:
        data = dict(data)
        data["d_grid"] = tuple(int(d) for d in data["d_grid"])
        data["p_grid"] = tuple(float(p) for p in data["p_grid"])
        data["splits"] = {
            name: SplitConfig(tuple(s["layout_ids"]), int(s["n_bases"]))
            for name, s in data["splits"].items()
        }
        return cls(**data)

    @classmethod
    def load(cls, path: str | Path = "configs/scenarios.json") -> ScenarioConfig:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass(frozen=True)
class Base:
    """The part of a scenario that is the same under every condition."""

    split: str
    base_id: int
    layout_id: int
    layout: tuple[str, ...]
    start: Cell
    goal: Cell
    workers: tuple[WorkerState, ...]
    worker_seed: int
    shortest_path: int


# --- seeds ---


def base_seed(split: str, base_id: int) -> np.random.SeedSequence:
    if base_id < 0:
        raise ValueError(f"base_id must be >= 0, got {base_id}")
    return np.random.SeedSequence([MASTER_SEED, SCENARIO_STREAM, SPLIT_CODE[split], base_id])


def _child(seq: np.random.SeedSequence, *key: int) -> np.random.Generator:
    """A fixed, stateless child of ``seq`` (unlike ``spawn``, which counts calls)."""
    return np.random.default_rng(
        np.random.SeedSequence(seq.entropy, spawn_key=(*seq.spawn_key, *key))
    )


# --- bases ---


@lru_cache(maxsize=1024)
def _layout(layout_id: int, height: int, width: int) -> GridMap:
    return make_layout(layout_id, height, width)


def bfs_distances(grid: GridMap, start: Cell) -> dict[Cell, int]:
    """Shortest-path length from ``start`` to every reachable free cell."""
    dist = {start: 0}
    queue = deque([start])
    while queue:
        cell = queue.popleft()
        for nxt in grid.free_neighbors(cell):
            if nxt not in dist:
                dist[nxt] = dist[cell] + 1
                queue.append(nxt)
    return dist


def free_cells(grid: GridMap) -> list[Cell]:
    """Free cells in row-major order."""
    return [(int(r), int(c)) for r, c in np.argwhere(~grid.blocked)]


def make_base(config: ScenarioConfig, split: str, base_id: int) -> Base:
    split_cfg = config.splits[split]
    if not 0 <= base_id < split_cfg.n_bases:
        raise ValueError(f"base_id {base_id} outside 0..{split_cfg.n_bases - 1} for {split}")
    first, last = split_cfg.layout_ids
    layout_id = first + base_id % (last - first)
    grid = _layout(layout_id, config.height, config.width)
    cells = free_cells(grid)
    seq = base_seed(split, base_id)

    # start uniform over free cells; goal uniform over cells at distance >= min_distance
    rng = _child(seq, _START_GOAL)
    for _ in range(MAX_START_TRIES):
        start = cells[int(rng.integers(len(cells)))]
        dist = bfs_distances(grid, start)
        far = [c for c in cells if dist.get(c, -1) >= config.min_distance]
        if far:
            goal = far[int(rng.integers(len(far)))]
            break
    else:
        raise RuntimeError(
            f"layout {layout_id}: no start with a goal at distance >= {config.min_distance}"
        )

    # workers on distinct free cells farther than the exclusion radius from the start
    rng = _child(seq, _WORKERS)
    radius = config.worker_exclusion_radius
    allowed = [c for c in cells if abs(c[0] - start[0]) + abs(c[1] - start[1]) > radius]
    if len(allowed) < config.n_workers:
        raise RuntimeError(f"layout {layout_id}: not enough cells for {config.n_workers} workers")
    picks = rng.choice(len(allowed), size=config.n_workers, replace=False)
    workers = []
    for i in np.sort(picks):
        pos = allowed[int(i)]
        headings = legal_headings(grid, pos)
        workers.append(
            WorkerState(pos=pos, heading=Heading(headings[int(rng.integers(len(headings)))]))
        )

    worker_seed = int(_child(seq, _WORKER_SEED).integers(2**63))
    return Base(
        split=split,
        base_id=base_id,
        layout_id=layout_id,
        layout=grid.to_strings(),
        start=start,
        goal=goal,
        workers=tuple(workers),
        worker_seed=worker_seed,
        shortest_path=dist[goal],
    )


# --- scenarios ---


def scenario_id(split: str, base_id: int, p: float, pattern: str, d: int) -> str:
    condition = f"consecutive-d{d}" if pattern == "consecutive" else pattern
    return f"{split}-b{base_id:05d}-p{p:.2f}-{condition}"


def make_scenario_from_base(
    config: ScenarioConfig, base: Base, p: float, pattern: str, d: int
) -> Scenario:
    """The base under one condition. The outage schedule depends on (base, pattern, d) only."""
    horizon = deadline(base.shortest_path)
    if pattern == "none":
        f, d, schedule = 0.0, 0, (False,) * horizon
    else:
        f = config.f
        if not is_feasible(horizon, f, d):
            raise ValueError(f"infeasible outage: T={horizon}, f={f}, d={d} (SPEC §2.7)")
        rng = _child(base_seed(base.split, base.base_id), _OUTAGES, PATTERN_CODE[pattern], d)
        schedule = tuple(bool(x) for x in outage_schedule(horizon, f, d, rng))
    return Scenario(
        scenario_id=scenario_id(base.split, base.base_id, p, pattern, d),
        split=base.split,
        layout_id=base.layout_id,
        base_id=base.base_id,
        layout=base.layout,
        start=base.start,
        goal=base.goal,
        workers=base.workers,
        p=p,
        worker_seed=base.worker_seed,
        pattern=pattern,
        d=d,
        f=f,
        schedule=schedule,
        shortest_path=base.shortest_path,
        horizon=horizon,
    )


def train_condition(config: ScenarioConfig, base_id: int) -> tuple[float, str, int]:
    """Random ``(p, pattern, d)`` for one training base.

    ``p`` uniform over the p grid; no outage with probability
    ``train_no_outage_share``; otherwise uniform over scattered and every
    consecutive ``d``.
    """
    rng = _child(base_seed("train", base_id), _TRAIN_CONDITION)
    p = config.p_grid[int(rng.integers(len(config.p_grid)))]
    if rng.random() < config.train_no_outage_share:
        return p, "none", 0
    outage = config.outage_conditions()
    pattern, d = outage[int(rng.integers(len(outage)))]
    return p, pattern, d


def generate_split(config: ScenarioConfig, split: str) -> list[Scenario]:
    """Every scenario of one split, in a fixed order."""
    n = config.splits[split].n_bases
    scenarios: list[Scenario] = []
    for base_id in range(n):
        base = make_base(config, split, base_id)
        if split == "train":
            p, pattern, d = train_condition(config, base_id)
            scenarios.append(make_scenario_from_base(config, base, p, pattern, d))
        else:
            for pattern, d in config.conditions():
                for p in config.p_grid:
                    scenarios.append(make_scenario_from_base(config, base, p, pattern, d))
    return scenarios


# --- files ---


def write_jsonl(scenarios: Iterable[Scenario], path: str | Path) -> str:
    """Write one scenario per line; return the file's SHA-256."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = "".join(sc.to_json() + "\n" for sc in scenarios).encode("utf-8")
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_scenarios(
    split: str, directory: str | Path = "scenarios", hashes: str | Path | None = None
) -> list[Scenario]:
    """Read ``<directory>/<split>.jsonl``.

    With ``hashes`` (e.g. ``configs/scenario_hashes.json``) the file's SHA-256
    must match the committed one, so everyone trains and evaluates on
    identical scenarios.
    """
    path = Path(directory) / f"{split}.jsonl"
    if hashes is not None:
        expected = json.loads(Path(hashes).read_text(encoding="utf-8"))["splits"][split]
        actual = sha256_file(path)
        if actual != expected:
            raise ValueError(
                f"{path} has SHA-256 {actual}, expected {expected}: regenerate with "
                "scripts/generate_scenarios.py and check generator_version"
            )
    with path.open(encoding="utf-8") as stream:
        return [Scenario.from_json(line) for line in stream if line.strip()]


# --- summary ---


def condition_name(sc: Scenario) -> str:
    return f"consecutive-d{sc.d}" if sc.pattern == "consecutive" else sc.pattern


def summarize(scenarios: Sequence[Scenario]) -> dict:
    """Counts per condition and p, horizons, and realized missing fractions (SPEC §2.7)."""
    by_condition: dict[str, list[float]] = {}
    for sc in sorted(scenarios, key=lambda s: (PATTERN_CODE[s.pattern], s.d)):
        by_condition.setdefault(condition_name(sc), []).append(sc.f_realized)
    realized = {
        name: {
            "count": len(values),
            "mean": round(float(np.mean(values)), 4),
            "min": round(float(np.min(values)), 4),
            "max": round(float(np.max(values)), 4),
        }
        for name, values in by_condition.items()
    }
    outage_means = [v["mean"] for k, v in realized.items() if k != "none"]
    horizons = [sc.horizon for sc in scenarios]
    return {
        "scenarios": len(scenarios),
        "bases": len({sc.base_id for sc in scenarios}),
        "layouts": len({sc.layout_id for sc in scenarios}),
        "per_p": dict(sorted(Counter(f"{sc.p:.2f}" for sc in scenarios).items())),
        "horizon": {
            "min": min(horizons),
            "mean": round(float(np.mean(horizons)), 1),
            "max": max(horizons),
        },
        "realized_f": realized,
        "largest_gap_between_outage_conditions": round(max(outage_means) - min(outage_means), 4)
        if outage_means
        else 0.0,
    }
