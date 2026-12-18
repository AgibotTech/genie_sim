# Copyright (c) 2023-2026, AgiBot Inc. All Rights Reserved.
# Author: Genie Sim Team
# License: Mozilla Public License Version 2.0

import importlib.util
import json
import math
import shutil
from pathlib import Path
import subprocess
import unittest
import tempfile
from fractions import Fraction
import h5py
import numpy as np
import pyarrow.parquet as pq
from PIL import Image


def fixture(p):
    n = 4
    p.mkdir()
    body = {
        "left_effector/position": 1,
        "right_effector/position": 1,
        "end/position": 6,
        "end/orientation": 8,
        "head/position": 3,
        "waist/position": 5,
    }
    fields = {
        "action": {**body, "joint/position": 14, "robot/velocity": 2},
        "state": {**body, "end/arm_orientation": 8, "end/arm_position": 6, "robot/position": 3, "robot/orientation": 4},
    }
    with h5py.File(p / "aligned_joints.h5", "w") as f:
        for i in range(n):
            f[f"{i}/main_timestamp"] = 33_333_333 * i
            for group, keys in fields.items():
                for name, width in keys.items():
                    f[f"{i}/{group}/{name}"] = np.zeros(width, dtype=np.float32)
            cam_dir = p / "camera" / str(i)
            cam_dir.mkdir(parents=True)
            for j, cam in enumerate(("head", "hand_left", "hand_right")):
                Image.new("RGB", (64, 64), (i * 62, j * 40, 80)).save(cam_dir / f"{cam}_color.jpg")
                Image.fromarray(np.full((64, 64), 500 + i, dtype=np.uint16)).save(cam_dir / f"{cam}_depth.png")
    with h5py.File(p / "aligned_joints_all.h5", "w") as f:
        for k in ("position", "effort", "velocity"):
            f[f"state/joint/{k}"] = np.zeros((n, 14), dtype=np.float32)


def inspect(f):
    call = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_frames",
        "-show_entries",
        "stream=time_base,avg_frame_rate:frame=best_effort_timestamp",
        "-of",
        "json",
        str(f),
    ]
    report = json.loads(subprocess.check_output(call))
    stream = report["streams"][0]
    return Fraction(stream["avg_frame_rate"]), [
        float(int(frame["best_effort_timestamp"]) * Fraction(stream["time_base"])) for frame in report["frames"]
    ]


def check_fps(converter):
    s = importlib.util.spec_from_file_location("converter", converter)
    mod = importlib.util.module_from_spec(s)
    s.loader.exec_module(mod)
    failures = []
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        src = p / "input"
        fixture(src)
        for fps in (15, 30, 29.97):
            dst = p / str(fps)
            assert mod.convert_cli(["--agibot-dir", str(src), "--output-dir", str(dst), "--fps", str(fps)]) == 0
            info = json.loads((dst / "meta/info.json").read_text())
            times = pq.read_table(dst / "data/chunk-000/episode_000000.parquet", columns=["timestamp"])[
                "timestamp"
            ].to_pylist()
            if info["fps"] != fps:
                failures.append(f"{fps}: meta.fps is {info['fps']}")
            for key, feature in info["features"].items():
                if feature.get("dtype") == "video" and feature["video_info"]["video.fps"] != fps:
                    failures.append(f"{fps}: {key} metadata FPS mismatch")
            tracks = sorted(dst.glob("videos/chunk-000/*/episode_000000.mp4"))
            assert len(tracks) == 6, tracks
            assert len(times) == 4, times
            assert all(math.isclose(t, i / fps, abs_tol=1e-7) for i, t in enumerate(times)), times
            for track in tracks:
                rate, pts = inspect(track)
                if len(pts) != len(times) or any(abs(a - b) > 1e-6 for a, b in zip(pts, times)):
                    failures.append(f"{fps}: {track.parent.name} rate {rate}; video PTS {pts}, parquet {times}")
            print(f"Checked {fps} fps: 6 tracks x 4 frames", flush=True)
    return failures


class ConverterFpsTest(unittest.TestCase):
    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "requires FFmpeg")
    def test_video_timestamps_and_metadata_match_parquet(self):
        converter = (
            Path(__file__).resolve().parents[1]
            / "src"
            / "geniesim_benchmark"
            / "dataset"
            / "convert"
            / "agibot_to_lerobot.py"
        )
        self.assertEqual(check_fps(converter), [])


if __name__ == "__main__":
    unittest.main()
