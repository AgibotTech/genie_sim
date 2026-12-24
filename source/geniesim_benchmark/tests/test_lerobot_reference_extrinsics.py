# Copyright (c) 2023-2026, AgiBot Inc. All Rights Reserved.
# Author: Genie Sim Team
# License: Mozilla Public License Version 2.0

import contextlib
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from geniesim_benchmark.dataset.convert import agibot_to_lerobot


class ReferenceExtrinsicsTest(unittest.TestCase):
    def setUp(self):
        try:
            import h5py
            import numpy as np
            import pyarrow as pa
            import pyarrow.parquet as pq
            from PIL import Image
        except ImportError as exc:
            self.skipTest(f"Conversion dependencies unavailable: {exc}")
        if shutil.which("ffmpeg") is None:
            self.skipTest("ffmpeg unavailable")
        self.h5py, self.np, self.pa, self.pq, self.Image = h5py, np, pa, pq, Image
        temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        self.root = Path(temporary_directory.name)

    def make_episode(self, frames):
        np = self.np
        src = self.root / "input"
        src.mkdir()
        common = {
            "left_effector/position": 1,
            "right_effector/position": 1,
            "end/position": 6,
            "end/orientation": 8,
            "head/position": 3,
            "waist/position": 5,
        }
        fields = {
            "action": {**common, "joint/position": 14, "robot/velocity": 2},
            "state": {
                **common,
                "end/arm_orientation": 8,
                "end/arm_position": 6,
                "robot/position": 3,
                "robot/orientation": 4,
            },
        }
        with self.h5py.File(src / "aligned_joints.h5", "w") as h5:
            for i in range(frames):
                h5[f"{i}/main_timestamp"] = i * 33333333
                for group, keys in fields.items():
                    for name, width in keys.items():
                        h5[f"{i}/{group}/{name}"] = np.zeros(width, dtype=np.float32)
        with self.h5py.File(src / "aligned_joints_all.h5", "w") as h5:
            for field in ("position", "effort", "velocity"):
                h5[f"state/joint/{field}"] = np.zeros((frames, 14), dtype=np.float32)
        for i in range(frames):
            folder = src / "camera" / str(i)
            folder.mkdir(parents=True)
            for camera in ("head", "hand_left", "hand_right"):
                self.Image.new("RGB", (64, 64), (0, 64, 128)).save(folder / f"{camera}_color.jpg")

        sensor = src / "parameters" / "sensor"
        sensor.mkdir(parents=True)
        for key in ("hand_left_rgbd", "hand_right_rgbd", "head_front_rgbd"):
            entries = [{"rotation": np.eye(3).tolist(), "translation": [i, 8, 7]} for i in range(frames)]
            (sensor / f"extrinsic_end_T_{key}_aligned.json").write_text(json.dumps(entries))
        return src

    def make_reference(self):
        np, pa, pq = self.np, self.pa, self.pq
        reference = self.root / "reference"
        path = reference / "data/chunk-000/episode_000000.parquet"
        path.parent.mkdir(parents=True)
        first = np.zeros(159, dtype=np.float32)
        # Independently specified schema offsets and distinct valid rotations.
        first[105:114] = [0, -1, 0, 1, 0, 0, 0, 0, 1]
        first[114:123] = [1, 0, 0, 0, 0, -1, 0, 1, 0]
        first[132:141] = [0, 0, 1, 0, 1, 0, -1, 0, 0]
        first[147:153] = [0.125, 0.25, 0.5, 0.375, 0.625, 0.875]
        first[156:159] = [1.125, 1.25, 1.5]
        # Deliberately conflicting native-camera fields; reference must not overwrite those.
        first[141:147] = 99
        first[153:156] = 99
        second = np.zeros(159, dtype=np.float32)
        pq.write_table(
            pa.table(
                {"observation.state": pa.array([first.tolist(), second.tolist()], type=pa.list_(pa.float32(), 159))}
            ),
            path,
        )
        return reference, first

    def check_conversion(self, frames, use_reference):
        np = self.np
        src = self.make_episode(frames)
        reference, first = self.make_reference()
        output = self.root / "output"
        args = ["--agibot-dir", str(src), "--output-dir", str(output), "--fps", "30"]
        if use_reference:
            args.extend(["--lerobot-ref-dir", str(reference)])
        log = io.StringIO()
        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            rc = agibot_to_lerobot.convert_cli(args)
        self.assertEqual(rc, 0, log.getvalue()[-1000:])
        parquet = self.pq.read_table(output / "data/chunk-000/episode_000000.parquet")
        actual = np.asarray(parquet["observation.state"].to_pylist())
        self.assertEqual(actual.shape, (frames, 159))
        expected = first if use_reference else np.zeros(159, dtype=np.float32)
        for start, stop in ((105, 114), (114, 123), (132, 141), (147, 150), (150, 153), (156, 159)):
            np.testing.assert_array_equal(actual[:, start:stop], np.tile(expected[start:stop], (frames, 1)))
        for start in (87, 96, 123):
            np.testing.assert_array_equal(actual[:, start : start + 9], np.tile(np.eye(3).ravel(), (frames, 1)))
        for start in (141, 144, 153):
            native = np.column_stack((np.arange(frames), np.full(frames, 8), np.full(frames, 7)))
            np.testing.assert_array_equal(actual[:, start : start + 3], native)

    def test_reference_first_row_is_used_for_all_frames(self):
        self.check_conversion(4, use_reference=True)

    def test_reference_not_limited_to_state_vector_width(self):
        self.check_conversion(160, use_reference=True)

    def test_no_reference_preserves_empty_fisheye_fields(self):
        self.check_conversion(4, use_reference=False)
