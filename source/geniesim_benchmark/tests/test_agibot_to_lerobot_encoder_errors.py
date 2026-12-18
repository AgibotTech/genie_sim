# Copyright (c) 2023-2026, AgiBot Inc. All Rights Reserved.
# Author: Genie Sim Team
# License: Mozilla Public License Version 2.0

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from geniesim_benchmark.dataset.convert import agibot_to_lerobot


class EncodeVideosFailureTest(TestCase):
    def setUp(self):
        temporary_directory = TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        self.output_dir = Path(temporary_directory.name)

    def test_required_rgb_encode_failure_raises(self):
        def encode(command, **_kwargs):
            if Path(command[-1]).parent.name == "observation.images.hand_right":
                return SimpleNamespace(returncode=8, stderr="Could not open output")
            return SimpleNamespace(returncode=0, stderr="")

        with patch.object(agibot_to_lerobot.subprocess, "run", side_effect=encode):
            with self.assertRaisesRegex(
                RuntimeError,
                r"observation\.images\.hand_right.*episode 7.*exit code 8.*Could not open output",
            ):
                agibot_to_lerobot.encode_videos(Path("/input"), self.output_dir, 7)

    def test_optional_depth_encode_failure_does_not_abort(self):
        def encode(command, **_kwargs):
            if Path(command[-1]).parent.name.endswith("_depth"):
                return SimpleNamespace(returncode=1, stderr="No depth input")
            return SimpleNamespace(returncode=0, stderr="")

        with patch.object(agibot_to_lerobot.subprocess, "run", side_effect=encode) as run:
            agibot_to_lerobot.encode_videos(Path("/input"), self.output_dir, 7)

        self.assertEqual(run.call_count, 6)
