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


class TaskLabelsTest(unittest.TestCase):
    def setUp(self):
        try:
            import h5py
            import numpy as np
            import pyarrow.parquet as pq
            from PIL import Image
        except ImportError as exc:
            self.skipTest(f"Conversion dependencies unavailable: {exc}")
        if shutil.which("ffmpeg") is None:
            self.skipTest("ffmpeg unavailable")
        self.h5py, self.np, self.pq, self.Image = h5py, np, pq, Image
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def episode(self, directory, metadata=None):
        directory.mkdir(parents=True)
        if metadata is not None:
            (directory / "data_info.json").write_text(json.dumps(metadata, ensure_ascii=False), encoding="utf-8")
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
        with self.h5py.File(directory / "aligned_joints.h5", "w") as h5:
            for i in range(2):
                h5[f"{i}/main_timestamp"] = i * 33333333
                for group, keys in fields.items():
                    for name, width in keys.items():
                        h5[f"{i}/{group}/{name}"] = self.np.full(width, i, dtype=self.np.float32)
        with self.h5py.File(directory / "aligned_joints_all.h5", "w") as h5:
            for key in ("position", "effort", "velocity"):
                h5[f"state/joint/{key}"] = self.np.zeros((2, 14), dtype=self.np.float32)
        for i in range(2):
            folder = directory / "camera" / str(i)
            folder.mkdir(parents=True)
            for key in ("head", "hand_left", "hand_right"):
                self.Image.new("RGB", (64, 64), (i * 80, 64, 128)).save(folder / f"{key}_color.jpg")

    def convert(self, source, output, extra=()):
        log = io.StringIO()
        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            try:
                rc = agibot_to_lerobot.convert_cli(["--agibot-dir", str(source), "--output-dir", str(output), *extra])
            except SystemExit as exc:
                rc = exc.code
        return rc, log.getvalue()

    def check_output(self, output, labels, episode_indices):
        meta = output / "meta"

        def jsonl(name):
            return [json.loads(line) for line in (meta / name).read_text(encoding="utf-8").splitlines()]

        self.assertEqual(jsonl("tasks.jsonl"), [{"task_index": i, "task": t} for i, t in enumerate(labels)])
        self.assertEqual(json.loads((meta / "info.json").read_text())["total_tasks"], len(labels))
        episodes = jsonl("episodes.jsonl")
        stats = jsonl("episodes_stats.jsonl")
        self.assertEqual(len(episodes), len(episode_indices))
        self.assertEqual(len(stats), len(episode_indices))
        for ep, idx in enumerate(episode_indices):
            table = self.pq.read_table(output / f"data/chunk-000/episode_{ep:06d}.parquet")
            self.assertEqual(table["task_index"].to_pylist(), [idx, idx])
            self.assertEqual(table["frame_index"].to_pylist(), [0, 1])
            self.assertEqual(table["index"].to_pylist(), [2 * ep, 2 * ep + 1])
            self.assertEqual([a[16] for a in table["action"].to_pylist()], [0, 1])
            self.assertEqual(episodes[ep], {"episode_index": ep, "tasks": [labels[idx]], "length": 2})
            self.assertEqual(
                stats[ep]["stats"]["task_index"],
                {"min": [idx], "max": [idx], "mean": [float(idx)], "std": [0.0], "count": [2]},
            )

    def test_same_family_distinct_commands_repeats_and_unknown(self):
        source = self.root / "batch"
        output = self.root / "out"
        red_first = "stack the blocks from bottom to top in the order of red, yellow, purple"
        purple_first = "stack the blocks from bottom to top in the order of purple, yellow, red"
        entries = [
            {"task_id": 7, "english_task_name": red_first, "task_name": "ignored"},
            {"task_id": 7, "english_task_name": purple_first},
            {"task_id": 7, "english_task_name": red_first},
            {"english_task_name": " ", "task_name": "叠毛巾"},
            {"english_task_name": "", "task_name": None},
            None,
        ]
        for i, data in reversed(list(enumerate(entries))):
            self.episode(source / f"ep{i}", data)
        rc, log = self.convert(source, output)
        self.assertEqual(rc, 0, log)
        self.check_output(output, [red_first, purple_first, "叠毛巾", ""], [0, 1, 0, 2, 3, 3])
        warnings = [line for line in log.splitlines() if "WARNING: no task instruction" in line]
        self.assertEqual(len(warnings), 2)
        self.assertIn("ep4", warnings[0])
        self.assertIn("ep5", warnings[1])

    def test_explicit_fallback_only_fills_missing_labels(self):
        source = self.root / "batch"
        output = self.root / "out"
        self.episode(source / "a", {"english_task_name": "Recorded instruction"})
        self.episode(source / "b")
        rc, log = self.convert(source, output, ["--fallback-task", "Explicit fallback"])
        self.assertEqual(rc, 0, log)
        self.check_output(output, ["Recorded instruction", "Explicit fallback"], [0, 1])

    def test_single_known_popcorn_without_metadata_uses_explicit_fallback(self):
        source = self.root / "ep"
        output = self.root / "out"
        self.episode(source)
        rc, log = self.convert(source, output, ["--fallback-task", "Pop the popcorn"])
        self.assertEqual(rc, 0, log)
        self.check_output(output, ["Pop the popcorn"], [0])

    def test_programmatic_manifest_remains_compatible(self):
        source = self.root / "ep"
        output = self.root / "out"
        self.episode(source, {"english_task_name": "Pick the cup"})
        with contextlib.redirect_stdout(io.StringIO()):
            result = agibot_to_lerobot.convert_agibot_to_lerobot(source, output)
        self.assertEqual(
            result,
            {
                "episodes": [{"episode_index": 0, "length": 2}],
                "total_episodes": 1,
                "total_frames": 2,
                "output_dir": str(output),
            },
        )
        self.check_output(output, ["Pick the cup"], [0])

    def test_malformed_metadata_preflight_does_not_write_earlier_episode(self):
        for i, content in enumerate(("{broken", "[]", '{"english_task_name": 42}')):
            with self.subTest(content=content):
                source = self.root / f"batch{i}"
                output = self.root / f"out{i}"
                self.episode(source / "a", {"english_task_name": "Valid"})
                self.episode(source / "b")
                (source / "b/data_info.json").write_text(content, encoding="utf-8")
                rc, log = self.convert(source, output)
                self.assertNotEqual(rc, 0)
                self.assertIn("data_info.json", log)
                self.assertFalse(output.exists())

    def test_blank_explicit_fallback_is_rejected_before_output(self):
        source = self.root / "ep"
        output = self.root / "out"
        self.episode(source)
        rc, log = self.convert(source, output, ["--fallback-task", " "])
        self.assertNotEqual(rc, 0)
        self.assertIn("--fallback-task", log)
        self.assertFalse(output.exists())
