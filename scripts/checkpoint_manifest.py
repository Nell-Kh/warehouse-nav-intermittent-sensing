"""Select the best validation checkpoint per run or verify the downloaded files."""

import argparse
import json
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile

from train import SEEDS

from whnav.agents.experiments import METHODS
from whnav.env.scenarios import sha256_file
from whnav.eval.results import read_rows

SCORE = "mean_return"


def copy_checkpoint(source: Path, destination: Path) -> None:
    """Replace a selected checkpoint atomically."""
    with NamedTemporaryFile(dir=destination.parent, suffix=".pt", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        shutil.copyfile(source, temporary)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def selected_name(method: str, seed: int, step: int) -> str:
    """Return the unique shared-drive basename for one run's chosen checkpoint."""
    return f"{method}_seed{seed}_step{step}.pt"


def select(results: Path, checkpoints: Path, selected: Path, manifest: Path) -> None:
    """Build the manifest only when all 15 completed validation curves exist."""
    entries = []
    sources = []
    for method in METHODS:
        for seed in SEEDS:
            name = f"{method}_seed{seed}"
            summary = json.loads((results / "runs" / f"{name}.json").read_text(encoding="utf-8"))
            curve = read_rows(results / "curves" / f"{name}.csv")
            if (
                curve.empty
                or set(curve.method) != {method}
                or set(curve.train_seed) != {seed}
                or not curve.env_steps.is_monotonic_increasing
                or curve.env_steps.duplicated().any()
                or summary["method"] != method
                or summary["seed"] != seed
                or curve.env_steps.iloc[-1] != summary["env_steps"]
                or summary["env_steps"] != summary["config"]["total_timesteps"]
            ):
                raise ValueError(f"missing, incomplete or mismatched validation data for {name}")
            ranked = curve.sort_values(
                [SCORE, "success_rate", "env_steps"], ascending=[False, False, True]
            )
            best = ranked.iloc[0]
            step = int(best.env_steps)
            source = checkpoints / method / f"seed{seed}" / f"step{step}.pt"
            filename = selected_name(method, seed, step)
            entries.append(
                {
                    "method": method,
                    "seed": seed,
                    "selected_step": step,
                    "val_score": float(best[SCORE]),
                    "file_name": filename,
                    "sha256": sha256_file(source),
                }
            )
            sources.append(source)

    selected.mkdir(parents=True, exist_ok=True)
    for source, entry in zip(sources, entries, strict=True):
        copy_checkpoint(source, selected / entry["file_name"])
    manifest.parent.mkdir(parents=True, exist_ok=True)
    temporary = manifest.with_suffix(".tmp")
    temporary.write_text(
        json.dumps({"score": SCORE, "checkpoints": entries}, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(manifest)
    verify(selected, manifest)


def verify(selected: Path, manifest: Path) -> None:
    """Verify the identity and SHA-256 of every expected checkpoint."""
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    entries = payload["checkpoints"]
    expected = {(method, seed) for method in METHODS for seed in SEEDS}
    actual = {(entry["method"], entry["seed"]) for entry in entries}
    if actual != expected or len(entries) != len(expected):
        raise ValueError("manifest must contain one checkpoint for each of the 15 runs")
    for entry in entries:
        filename = selected_name(entry["method"], entry["seed"], entry["selected_step"])
        if filename != entry["file_name"]:
            raise ValueError(f"invalid manifest file name {entry['file_name']!r}")
        if sha256_file(selected / filename) != entry["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {filename}")
    print(f"Verified {len(entries)} checkpoint hashes")


def main() -> None:
    """Select checkpoints or verify a previously selected set."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("select", "verify"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    parser.add_argument("--selected", type=Path, default=Path("checkpoints/selected"))
    parser.add_argument("--manifest", type=Path, default=Path("configs/checkpoints_manifest.json"))
    args = parser.parse_args()
    if args.command == "select":
        select(args.results, args.checkpoints, args.selected, args.manifest)
    else:
        verify(args.selected, args.manifest)


if __name__ == "__main__":
    main()
