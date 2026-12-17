"""Demo video for the presentation (ENV-8): two controllers side by side on one scenario.

    python scripts/make_demo_video.py                              # last-seen A* vs freeze
    python scripts/make_demo_video.py --scenario test-b00012-p0.70-consecutive-d11

Without --scenario it picks the first test scenario with the longest outages where the
left controller succeeds and the right one does not. Writes results/video/demo.gif
(and demo.mp4 when ffmpeg is installed) at 4 frames per second.

The learned methods join CONTROLLERS once their policy controller and checkpoints are
merged (RL-5); the final video compares method 1 with method 3 (SPEC §8, ENV-8).
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from whnav.env.render import render_frame
from whnav.env.scenario import Scenario
from whnav.env.scenarios import ScenarioConfig, generate_split, load_scenarios
from whnav.env.warehouse_env import WarehouseEnv
from whnav.eval.controller import Controller
from whnav.eval.prediction import static_info
from whnav.planners.references import FreezeHeuristic, LastSeenAStar, PrivilegedAStar

CONTROLLERS: dict[str, tuple[str, Callable[[], Controller]]] = {
    "lastseen": ("Last-seen A*", LastSeenAStar),
    "freeze": ("Freeze heuristic", FreezeHeuristic),
    "privileged": ("Privileged A*", PrivilegedAStar),
}
FPS, HOLD_SECONDS = 4, 2


@dataclass(frozen=True)
class State:
    robot: tuple[int, int]
    workers: tuple[tuple[int, int], ...]
    obs: dict[str, np.ndarray]


def play(scenario: Scenario, name: str) -> tuple[str, list[State]]:
    """Run one controller; return its outcome and the state at reset and after every step,
    the final one included (so a collision is shown as it happens)."""
    _, make = CONTROLLERS[name]
    controller = make()
    env = WarehouseEnv([scenario])
    obs, info = env.reset(options={"scenario": scenario})
    controller.reset(static_info(scenario))
    states = [State(info["robot"], tuple(info["worker_positions"]), obs)]
    while True:
        action = controller.act(obs, info) if controller.privileged else controller.act(obs)
        obs, _, terminated, truncated, info = env.step(action)
        states.append(State(info["robot"], tuple(info["worker_positions"]), obs))
        if terminated or truncated:
            return info["outcome"], states


def pick_scenario(scenarios: list[Scenario], left: str, right: str) -> Scenario:
    """The first scenario with the longest outages where left succeeds and right does not."""
    longest = max(sc.d for sc in scenarios)
    for sc in scenarios:
        if sc.pattern == "consecutive" and sc.d == longest:
            if play(sc, left)[0] == "success" and play(sc, right)[0] != "success":
                return sc
    raise RuntimeError(f"no scenario where {left} succeeds and {right} does not")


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
    parser.add_argument("--left", default="lastseen", choices=CONTROLLERS)
    parser.add_argument("--right", default="freeze", choices=CONTROLLERS)
    parser.add_argument("--scenario", help="a test scenario id; default: picked automatically")
    parser.add_argument("--config", default="configs/scenarios.json")
    parser.add_argument("--scenarios", default="scenarios")
    parser.add_argument("--hashes", default="configs/scenario_hashes.json")
    parser.add_argument("--out", default="results/video")
    args = parser.parse_args()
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
