"""The demo video script (ENV-8): two controllers side by side."""

import importlib.util
import sys
from pathlib import Path

from PIL import Image

from whnav.env.scenario import make_scenario

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "make_demo_video", ROOT / "scripts" / "make_demo_video.py"
)
demo = importlib.util.module_from_spec(spec)
sys.modules["make_demo_video"] = demo  # dataclasses look their module up here
spec.loader.exec_module(demo)

LOOP = ["#########", "#.......#", "#.#####.#", "#.......#", "#########"]
SCENARIO = make_scenario(
    LOOP,
    (1, 1),
    (3, 7),
    p=1.0,
    pattern="consecutive",
    d=2,
    f=0.25,
    schedule=[False, True, True] + [False] * 13,
)


def test_play_records_the_final_state():
    outcome, states = demo.play(SCENARIO, "lastseen")
    assert outcome == "success"
    assert states[-1].robot == SCENARIO.goal and len(states) == SCENARIO.shortest_path + 1


def test_frames_cover_the_longer_episode_then_hold(tmp_path):
    lengths = [len(demo.play(SCENARIO, name)[1]) for name in ("lastseen", "freeze")]
    frames = demo.side_by_side(SCENARIO, "lastseen", "freeze")
    assert len(frames) == max(lengths) + demo.FPS * demo.HOLD_SECONDS
    assert len({f.shape for f in frames}) == 1
    gif = demo.write(frames, tmp_path)[0]
    # identical frames are merged into one longer frame, so check the playing time
    image = Image.open(gif)
    total_ms = 0
    for i in range(image.n_frames):
        image.seek(i)
        total_ms += image.info["duration"]
    assert total_ms == len(frames) * 1000 // demo.FPS


def test_methods_register_without_the_checkpoints(tmp_path):
    demo.add_methods(tmp_path / "missing.json", tmp_path, seed=1)
    assert "planner" in demo.CONTROLLERS
    assert not set(demo.LEARNED) & set(demo.CONTROLLERS)
