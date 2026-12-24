# Copyright (c) 2023-2026, AgiBot Inc. All Rights Reserved.
# Author: Genie Sim Team
# License: Mozilla Public License Version 2.0

from geniesim_teleop.data_recording.extract_ros_bag import merge_camera


def test_camera_chunks_follow_the_sampling_order(tmp_path):
    for chunk in reversed(range(11)):
        for frame in (10, 2):
            directory = tmp_path / f"camera_{chunk}" / str(frame)
            directory.mkdir(parents=True)
            (directory / "stamp").write_text(f"{chunk}:{frame}")

    merge_camera(tmp_path)

    frames = tmp_path / "camera"
    result = [(frames / str(i) / "stamp").read_text() for i in range(22)]
    assert result == [f"{chunk}:{frame}" for chunk in range(11) for frame in (2, 10)]


def test_camera_merge_leaves_unrelated_directories_alone(tmp_path):
    backup = tmp_path / "camera_backup" / "0"
    backup.mkdir(parents=True)
    (backup / "stamp").write_text("saved")

    merge_camera(tmp_path)

    assert (backup / "stamp").read_text() == "saved"
    assert not list((tmp_path / "camera").iterdir())
