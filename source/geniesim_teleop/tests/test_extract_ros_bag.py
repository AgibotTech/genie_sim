# Copyright (c) 2023-2026, AgiBot Inc. All Rights Reserved.
# Author: Genie Sim Team
# License: Mozilla Public License Version 2.0

import asyncio

import h5py
import numpy as np
from geniesim_teleop.data_recording.extract_ros_bag import Ros_Extrater
from rosbags.rosbag2 import Writer
from rosbags.typesys import Stores, get_typestore


def test_rounded_window_retains_both_endpoints(tmp_path):
    store = get_typestore(Stores.ROS2_HUMBLE)
    types = store.types
    bag = tmp_path / "bag"
    empty = np.array([], dtype=np.float64)
    tf = types["geometry_msgs/msg/Transform"](
        types["geometry_msgs/msg/Vector3"](0.0, 0.0, 0.0),
        types["geometry_msgs/msg/Quaternion"](0.0, 0.0, 0.0, 1.0),
    )
    with Writer(bag, version=9) as writer:
        joints = writer.add_connection("/joint_states", "sensor_msgs/msg/JointState", typestore=store)
        transforms = writer.add_connection("/tf", "tf2_msgs/msg/TFMessage", typestore=store)
        # The 10 Hz sampling grid starts at the second message. Both endpoints
        # differ from their four-decimal keys by one microsecond.
        for i, ns in enumerate([0, 99_999_000, 200_000_000, 300_001_000]):
            header = types["std_msgs/msg/Header"](types["builtin_interfaces/msg/Time"](0, ns), "world")
            joint = types[joints.msgtype](header, ["joint"], np.array([float(i)]), empty, empty)
            pose = types["geometry_msgs/msg/TransformStamped"](header, "arm_base", tf)
            writer.write(joints, ns, store.serialize_cdr(joint, joints.msgtype))
            writer.write(transforms, ns, store.serialize_cdr(types[transforms.msgtype]([pose]), transforms.msgtype))

    info = {
        "robot_init_position": [0, 0, 0],
        "robot_init_rotation": [1, 0, 0, 0],
        "camera_info": {},
        "robot_name": "test",
        "scene_name": "test",
        "scene_usd": "",
        "object_names": {"object_prims": [], "articulated_object_prims": {}},
        "frame_status": [],
        "fps": 10,
        "light_config": {},
        "gripper_names": [],
        "playback_timerange": [],
        "arm_base_prim_path": "arm_base",
    }
    extractor = Ros_Extrater(str(bag), str(tmp_path), info)
    extractor.with_img = extractor.with_video = False
    asyncio.run(extractor.extract())

    with h5py.File(tmp_path / "aligned_joints_all.h5") as hdf:
        np.testing.assert_array_equal(hdf["timestamp"][:], [0.1, 0.2, 0.3])
        np.testing.assert_array_equal(hdf["state/joint/position"][:, 0], [1, 2, 3])
