"""Demo video for the presentation (ENV-8): two controllers side by side on one scenario.

    python scripts/make_demo_video.py                              # method 1 vs method 3
    python scripts/make_demo_video.py --left planner --right lastseen
    python scripts/make_demo_video.py --scenario test-b00012-p0.70-consecutive-d11

Without --scenario it picks the first test scenario with the longest outages where the
left controller succeeds and the right one fails while its sensor is off, so the clip
is an illustration, not a typical episode. Writes results/video/demo.gif (and demo.mp4
when ffmpeg is installed) at 4 frames per second.

The learned methods load the selected checkpoint of --seed from the models-v1 release
(checkpoints/selected/ and configs/checkpoints_manifest.json) and sample their actions
with the same per-scenario seed as the final evaluation.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
from PIL import Image

from whnav.env.observation import Scalar
from whnav.env.render import render_frame
from whnav.env.scenario import Scenario
from whnav.env.scenarios import ScenarioConfig, generate_split, load_scenarios
from whnav.env.warehouse_env import WarehouseEnv
from whnav.eval.controller import Controller
from whnav.eval.prediction import static_info
from whnav.planners.motion_planner import MotionPredictingPlanner, load_motion_planner_config
from whnav.planners.references import FreezeHeuristic, LastSeenAStar, PrivilegedAStar
from whnav.planners.tracker import load_tracker_config

# key -> (label, factory, train seed passed to the episode seed)
CONTROLLERS: dict[str, tuple[str, Callable[[], Controller], int]] = {
    "lastseen": ("Last-seen A*", LastSeenAStar, -1),
    "freeze": ("Freeze heuristic", FreezeHeuristic, -1),
    "privileged": ("Privileged A*", PrivilegedAStar, -1),
}
LEARNED = {
    "ppo4": "Method 1 (PPO, 4 frames)",
    "rppo": "Method 2 (recurrent PPO)",
    "rppo_aux": "Method 3 (recurrent PPO + aux)",
}


def add_methods(manifest: Path, checkpoints: Path, seed: int) -> None:
    """Register the motion planner and the three learned methods at one training seed."""
    CONTROLLERS["planner"] = (
        "Method 4 (motion planner)",
        partial(
            MotionPredictingPlanner,
            load_motion_planner_config("configs/motion_planner.json"),
            load_tracker_config("configs/planner_tracker.json"),
        ),
        -1,
    )
    if not manifest.is_file():
        return
    from whnav.agents.checkpoints import load_controller

    for entry in json.loads(manifest.read_text(encoding="utf-8"))["checkpoints"]:
        if entry["seed"] == seed and entry["method"] in LEARNED:
            path = checkpoints / entry["file_name"]
            label = f"{LEARNED[entry['method']]}, seed {seed}"
            CONTROLLERS[entry["method"]] = (label, partial(load_controller, path, threads=1), seed)


FPS, HOLD_SECONDS = 4, 2


@dataclass(frozen=True)
class State:
    robot: tuple[int, int]
    workers: tuple[tuple[int, int], ...]
    obs: dict[str, np.ndarray]


def play(scenario: Scenario, name: str) -> tuple[str, list[State]]:
    """Run one controller; return its outcome and the state at reset and after every step,
    the final one included (so a collision is shown as it happens)."""
    _, make, train_seed = CONTROLLERS[name]
    controller = make()
    env = WarehouseEnv([scenario])
    obs, info = env.reset(options={"scenario": scenario})
    controller.reset(static_info(scenario, train_seed))
    states = [State(info["robot"], tuple(info["worker_positions"]), obs)]
    while True:
        action = controller.act(obs, info) if controller.privileged else controller.act(obs)
        obs, _, terminated, truncated, info = env.step(action)
        states.append(State(info["robot"], tuple(info["worker_positions"]), obs))
        if terminated or truncated:
            return info["outcome"], states


def pick_scenario(scenarios: list[Scenario], left: str, right: str) -> Scenario:
    """The first scenario with the longest outages where left succeeds and right fails
    while its sensor is off, so the clip shows what the outage costs."""
    longest = max(sc.d for sc in scenarios)
    for sc in scenarios:
        if sc.pattern == "consecutive" and sc.d == longest:
            outcome, states = play(sc, right)
            blind = states[-1].obs["scalars"][Scalar.VALID] < 0.5
            if outcome != "success" and blind and play(sc, left)[0] == "success":
                return sc
    raise RuntimeError(f"no scenario where {left} succeeds and {right} fails during an outage")


def side_by_side(scenario: Scenario, left: str, right: str) -> list[np.ndarray]:
    """One frame per state; the episode that ends first holds its last frame."""
    runs = [(name, *play(scenario, name)) for name in (left, right)]
    length = max(len(states) for _, _, states in runs)
    frames = []
    for t in range(length):
        halves = []
        for name, outcome, states in runs:
            i = min(t, len(states) - 1)
            state = states[i]
            last = len(states) - 1
            status = f"{outcome.upper()} at step {last}" if i == last else f"step {i}"
            halves.append(
                render_frame(
                    scenario.grid,
                    state.robot,
                    scenario.goal,
                    state.workers,
                    state.obs,
                    title=f"{CONTROLLERS[name][0]}   {status}",
                    collided=i == last and outcome == "collision",
                )
            )
        frames.append(np.concatenate(halves, axis=1))
    return frames + [frames[-1]] * (FPS * HOLD_SECONDS)


def write(frames: list[np.ndarray], out: Path) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    gif = out / "demo.gif"
    images = [Image.fromarray(f) for f in frames]
    images[0].save(gif, save_all=True, append_images=images[1:], duration=1000 // FPS, loop=0)
    written = [gif]
    if shutil.which("ffmpeg"):
        mp4 = out / "demo.mp4"
        h, w = frames[0].shape[:2]
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24"]
        cmd += ["-s", f"{w}x{h}", "-r", str(FPS), "-i", "-", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2"]
        cmd += ["-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", str(mp4)]
        subprocess.run(cmd, input=b"".join(f.tobytes() for f in frames), check=True)
        written.append(mp4)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    keys = [*CONTROLLERS, "planner", *LEARNED]
    parser.add_argument("--left", default="ppo4", choices=keys)
    parser.add_argument("--right", default="rppo_aux", choices=keys)
    parser.add_argument("--seed", type=int, default=1, help="training seed of the learned runs")
    parser.add_argument("--manifest", default="configs/checkpoints_manifest.json")
    parser.add_argument("--checkpoints", default="checkpoints/selected")
    parser.add_argument("--scenario", help="a test scenario id; default: picked automatically")
    parser.add_argument("--config", default="configs/scenarios.json")
    parser.add_argument("--scenarios", default="scenarios")
    parser.add_argument("--hashes", default="configs/scenario_hashes.json")
    parser.add_argument("--out", default="results/video")
    args = parser.parse_args()
    add_methods(Path(args.manifest), Path(args.checkpoints), args.seed)
    for name in (args.left, args.right):
        if name not in CONTROLLERS:
            parser.error(f"{name} needs the checkpoints from the models-v1 release")
    try:
        scenarios = load_scenarios("test", directory=args.scenarios, hashes=args.hashes)
    except FileNotFoundError:
        scenarios = generate_split(ScenarioConfig.load(args.config), "test")
    if args.scenario:
        scenario = next(sc for sc in scenarios if sc.scenario_id == args.scenario)
    else:
        scenario = pick_scenario(scenarios, args.left, args.right)
    frames = side_by_side(scenario, args.left, args.right)
    for path in write(frames, Path(args.out)):
        print(f"{path}  ({scenario.scenario_id}, {len(frames)} frames)")


if __name__ == "__main__":
    main()
