# License: Mozilla Public License Version 2.0

"""Export completion must account for the observation files it copies."""

import json
from pathlib import Path

import pytest

from geniesim_teleop.data_recording import sim_data_converter as converter


@pytest.mark.parametrize(
    "in_place,source_name,output_name",
    [
        (True, "head_front_rgbd.mp4", "head_color.mp4"),
        (False, "hand_left_color.mp4", "hand_left_color.mp4"),
    ],
)
def test_updated_camera_source_invalidates_export(tmp_path, monkeypatch, in_place, source_name, output_name):
    record = tmp_path / "episode"
    output = record if in_place else tmp_path / "output"
    source = record / "observations/videos" / source_name
    source.parent.mkdir(parents=True)
    source.write_bytes(b"original")
    (record / "metadata.yaml").write_text("rosbag2_bagfile_information: {starting_time: {nanoseconds_since_epoch: 0}}")
    (record / "state.json").write_text(json.dumps({"frames": [{"time_stamp": 0}], "cameras": {}}))

    # Exercise staging, observation copying and the completion marker without joint data.
    def write_episode(self):
        root = Path(self._output_path)
        (root / "post_proc").mkdir()
        (root / "meta_info.json").write_text("{}")

    monkeypatch.setattr(converter, "_prepare_teleop_input", lambda *args: None)
    monkeypatch.setattr(converter.SimDataConverter, "_write_episode", write_episode)
    job = converter.SimDataConverter(record, output, job_id=0, task_id=0, episode_id=0)
    job.convert()
    published = output / "observations/videos" / output_name
    assert published.read_bytes() == b"original"
    assert converter.export_complete(record, output)

    source.write_bytes(b"replacement")
    assert not converter.export_complete(record, output)
    job.convert()
    assert published.read_bytes() == b"replacement"
    assert converter.export_complete(record, output)
