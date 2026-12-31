# Copyright (c) 2023-2026, AgiBot Inc. All Rights Reserved.
# Author: Genie Sim Team
# License: Mozilla Public License Version 2.0

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import h5py

from server.recording.extract_ros_bag import merge_camera, merge_h5, merge_state_json


class MergeCameraTest(TestCase):
    def test_camera_frames_follow_the_same_order_as_state_and_joints(self):
        for count, mixed_padding in ((10, False), (11, False), (12, True)):
            with self.subTest(count=count, mixed_padding=mixed_padding), TemporaryDirectory() as work:
                root = Path(work)
                for chunk in reversed(range(count)):
                    name = f"{chunk:02d}" if mixed_padding and chunk % 2 == 0 else str(chunk)
                    camera_frame = root / f"camera_{name}" / "0"
                    camera_frame.mkdir(parents=True)
                    (camera_frame / "source_frame.txt").write_text(str(chunk), encoding="utf-8")
                    (root / f"state_{chunk}.json").write_text(
                        json.dumps({"frames": [{"source_id": chunk}]}), encoding="utf-8"
                    )
                    with h5py.File(root / f"aligned_joints_all_{chunk}.h5", "w") as h5:
                        h5.create_dataset("timestamp", data=[chunk])
                        h5.create_dataset("state/joint/position", data=[[chunk]])
                        h5.create_dataset("action/joint/position", data=[[chunk]])

                merge_camera(root)
                merge_h5(root)
                merge_state_json(root)

                camera = root / "camera"
                self.assertEqual({p.name for p in camera.iterdir()}, {str(i) for i in range(count)})
                camera_ids = [
                    int((camera / str(i) / "source_frame.txt").read_text(encoding="utf-8")) for i in range(count)
                ]
                state = json.loads((root / "state.json").read_text(encoding="utf-8"))
                self.assertEqual([row["source_id"] for row in state["frames"]], list(range(count)))
                with h5py.File(root / "aligned_joints_all.h5") as h5:
                    self.assertEqual(h5["state/joint/position"][:, 0].tolist(), list(range(count)))
                    self.assertEqual(camera_ids, h5["state/joint/position"][:, 0].tolist())

    def test_numeric_inner_order_and_unrelated_file_are_unchanged(self):
        with TemporaryDirectory() as work:
            root = Path(work)
            (root / "camera_notes.txt").write_text("unrelated", encoding="utf-8")
            for name in ("10", "2", "0"):
                frame = root / "camera_0" / name
                frame.mkdir(parents=True)
                (frame / "source_frame.txt").write_text(name, encoding="utf-8")

            merge_camera(root)

            self.assertEqual((root / "camera_notes.txt").read_text(encoding="utf-8"), "unrelated")
            ids = [(root / "camera" / str(i) / "source_frame.txt").read_text(encoding="utf-8") for i in range(3)]
            self.assertEqual(ids, ["0", "2", "10"])
