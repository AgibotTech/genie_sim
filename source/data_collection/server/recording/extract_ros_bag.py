# Copyright (c) 2023-2026, AgiBot Inc. All Rights Reserved.
# Author: Genie Sim Team
# License: Mozilla Public License Version 2.0

import asyncio
import concurrent.futures
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import h5py
import numpy as np
from rosbags.highlevel import AnyReader
from rosbags.image import message_to_cvimage
from rosbags.typesys import Stores, get_typestore

sys.path.insert(0, os.path.dirname(__file__))
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "../.."))
sys.path.append(project_root)
from sim_version_constants import SIM_RAW_DATA_VERSION
from server.recording.derive_fields import compute_raw_derive_arrays

from common.base_utils.logger import logger
from common.base_utils.name_utils import joint_state_order_key
from common.base_utils.transform_utils import (
    calculate_y_axis_projection,
    mat2euler,
    mat2quat,
    pose2mat,
    quat_wxyz_to_xyzw,
    transform_world_axis_to_robot_axis,
    world_to_robot_base,
)
from server.generated_geometry_state import merge_generated_geometry_sidecars

try:
    from .utils.async_json_writer import AsyncJSONWriter
    from .utils.semantic_utils import (
        change_bbox_order,
        generate_pointcloud,
        get_class_id_by_semantic,
        get_group_id_by_semantic,
        get_polys_bounding,
        get_semantic_by_group_id,
        get_semantic_dict_by_msgs,
        label_to_color,
    )
except ImportError:
    from utils.async_json_writer import AsyncJSONWriter
    from utils.semantic_utils import (
        change_bbox_order,
        generate_pointcloud,
        get_class_id_by_semantic,
        get_group_id_by_semantic,
        get_polys_bounding,
        get_semantic_by_group_id,
        get_semantic_dict_by_msgs,
        label_to_color,
    )

count = 0


def _drop_playback_boundary_artifacts(
    frames,
    timestamps,
    episode_state,
    robot_info,
    playback_timerange,
    pos_jump_thresh=0.03,
    return_thresh=0.005,
    max_drop_run=5,
):
    """Trim a contiguous run of object-position artifact frames that leak
    past ``playback_timerange.end``.

    At each playback subrange end we scan up to ``max_drop_run`` candidate
    frames forward looking for the pattern ``A → B → B → ... → A``: a run
    of frames whose max-object delta from the reference (last frame before
    the boundary) is above ``pos_jump_thresh``, terminated by a frame whose
    delta drops back within ``return_thresh``. The whole jump-run is dropped.
    Frames whose delta sits between the two thresholds (genuine task motion)
    abort the scan to avoid over-trimming. All parallel per-frame lists
    (frames, timestamps, episode_state, robot_info) are kept in sync.
    """
    if not playback_timerange or not frames:
        return 0

    n_frames_before = len(frames)
    ends = sorted({
        sr[1] for sr in playback_timerange
        if isinstance(sr, (list, tuple)) and len(sr) >= 2
    })
    drop_idx = set()
    for end_t in ends:
        boundary = next(
            (i for i, f in enumerate(frames)
             if f.get("time_stamp", 0) > end_t and i not in drop_idx),
            None,
        )
        if boundary is None or boundary == 0:
            continue
        ref_i = boundary - 1
        while ref_i >= 0 and ref_i in drop_idx:
            ref_i -= 1
        if ref_i < 0:
            continue
        ref_objs = frames[ref_i].get("objects", {})

        candidates = []  # list of (cand_idx, max_delta_meters)
        stable_found = False
        # Scan max_drop_run+1 frames so the stable frame itself fits inside the
        # window: we can commit up to max_drop_run consecutive jump frames.
        for k in range(max_drop_run + 1):
            cand = boundary + k
            if cand >= len(frames) or cand in drop_idx:
                break
            cand_objs = frames[cand].get("objects", {})
            best_delta = 0.0
            for name, ref_obj in ref_objs.items():
                if name not in cand_objs:
                    continue
                A = ref_obj.get("pose")
                B = cand_objs[name].get("pose")
                if not (A and B):
                    continue
                try:
                    A_t = np.array([A[0][3], A[1][3], A[2][3]], dtype=float)
                    B_t = np.array([B[0][3], B[1][3], B[2][3]], dtype=float)
                except (IndexError, TypeError):
                    continue
                d = float(np.linalg.norm(B_t - A_t))
                if d > best_delta:
                    best_delta = d

            if best_delta <= return_thresh:
                # Frame has converged back to the reference — end of run.
                stable_found = True
                break
            if best_delta >= pos_jump_thresh:
                candidates.append((cand, best_delta))
            else:
                # Mid-range delta: likely real task motion, abort to be safe.
                break

        if stable_found:
            for cand, delta in candidates:
                drop_idx.add(cand)
                logger.warning(
                    f"Drop playback boundary artifact frame {cand} "
                    f"(t={frames[cand].get('time_stamp', 0):.3f}, "
                    f"|delta|={delta*1000:.2f}mm) after playback end={end_t:.3f}"
                )

    if not drop_idx:
        return 0

    for idx in sorted(drop_idx, reverse=True):
        if idx < len(frames):
            del frames[idx]
        if idx < len(timestamps):
            del timestamps[idx]
        for outer in ("joint", "joint_action"):
            outer_dict = episode_state.get(outer, {})
            for inner in ("position", "velocity", "effort"):
                lst = outer_dict.get(inner)
                if isinstance(lst, list) and idx < len(lst):
                    del lst[idx]
        end_dict = episode_state.get("end", {})
        for inner in ("position", "orientation", "arm_position", "arm_orientation"):
            lst = end_dict.get(inner)
            if isinstance(lst, list) and idx < len(lst):
                del lst[idx]
        eff_dict = episode_state.get("effector", {})
        for inner in ("index", "force"):
            lst = eff_dict.get(inner)
            if isinstance(lst, list) and idx < len(lst):
                del lst[idx]
        for inner in (
            "position", "orientation", "orientation_drift",
            "position_drift", "velocity",
        ):
            lst = robot_info.get(inner)
            if isinstance(lst, list) and idx < len(lst):
                del lst[idx]

    logger.warning(
        f"Trimmed {len(drop_idx)} playback boundary artifact frame(s) "
        f"({n_frames_before} → {len(frames)})"
    )
    return len(drop_idx)


def merge_camera(root):
    """
    Move folders 0, 1, 2... from camera_0, camera_1, camera_2 ...
    all to dst_root/camera/0, 1, 2..., with globally continuous indices
    """
    root = Path(root)
    dst = root / "camera"
    dst.mkdir(exist_ok=True)

    global_idx = 0

    def chunk_order(path):
        suffix = path.name.removeprefix("camera_")
        if suffix.isascii() and suffix.isdecimal():
            return (0, int(suffix), path.name)
        return (1, 0, path.name)

    # Match the numeric chunk order used for joints and state.
    for camera_dir in sorted(root.glob("camera_*"), key=chunk_order):
        if not camera_dir.is_dir():
            continue
        for seq_dir in sorted(
            camera_dir.iterdir(),
            key=lambda p: int(p.name) if p.name.isdigit() else float("inf"),
        ):
            if not seq_dir.is_dir():
                continue
            target_dir = dst / str(global_idx)
            if os.path.exists(target_dir):
                shutil.rmtree(target_dir)
            shutil.move(str(seq_dir), str(target_dir))
            global_idx += 1
        shutil.rmtree(camera_dir)
    logger.info("Camera merged and original files deleted.")


def check_camera(root: str):
    REQUIRED = [
        "hand_left_color.jpg",
        "hand_right_color.jpg",
        "head_color.jpg",
        "hand_left_depth.png",
        "hand_right_depth.png",
        "head_depth.png",
    ]
    root = Path(root) / "camera"
    if not root.exists():
        logger.info("camera directory does not exist")
        return

    folders = sorted(
        [p for p in root.iterdir() if p.is_dir() and p.name.isdigit()],
        key=lambda p: int(p.name),
    )
    if not folders:
        logger.info("No integer subfolders under camera directory")
        return

    file_map = {rf: {} for rf in REQUIRED}
    for folder in folders:
        idx = int(folder.name)
        for rf in REQUIRED:
            fp = folder / rf
            if fp.exists():
                file_map[rf][idx] = fp

    max_idx = int(folders[-1].name)
    for folder in folders:
        cur_idx = int(folder.name)
        for rf in REQUIRED:
            tgt = folder / rf
            if tgt.exists():
                continue
            for j in range(cur_idx + 1, max_idx + 1):
                src = file_map[rf].get(j)
                if src and src.exists():
                    shutil.copy2(src, tgt)
                    logger.info(f"[{cur_idx}] Missing {rf} → copied from {j}")
                    break
            else:
                logger.info(f"[{cur_idx}] Missing {rf} and no subsequent copy, skipping")


def merge_state_json(root):
    root = Path(root)
    files = sorted(root.glob("state_*.json"), key=lambda p: int(p.stem.split("_")[1]))
    if not files:
        raise ValueError(f"No state chunks found in {root}")
    with open(files[0], "r", encoding="utf-8") as f:
        base = json.load(f)
    merged_frames = []
    for fp in files:
        with open(fp, "r", encoding="utf-8") as f:
            data = json.load(f)
        merged_frames.extend(data.get("frames", []))
    if not merged_frames:
        raise ValueError(f"No state frames found in {root}")
    base["frames"] = merged_frames
    base["sim_raw_data_version"] = SIM_RAW_DATA_VERSION
    # FEM recording writes a temporary _cloth_frames.json during stop_recording.
    # Each entry includes a timestamp and deformable mesh metadata.
    # Match cloth samples by nearest timestamp into each state frame.
    cloth_meta = root / "_cloth_frames.json"
    if cloth_meta.exists():
        try:
            with open(cloth_meta, "r", encoding="utf-8") as f:
                cloth_data = json.load(f)
            cloth_frames = cloth_data.get("frames", [])
            if cloth_frames:
                cloth_ts = [c["time_stamp"] for c in cloth_frames]
                # Find the nearest cloth sample for each state frame.
                for sf in merged_frames:
                    ts = sf.get("time_stamp")
                    if ts is None:
                        continue
                    # Scan timestamps linearly; recordings have few cloth frames.
                    nearest_i, nearest_d = 0, float("inf")
                    for j, t in enumerate(cloth_ts):
                        d = abs(t - ts)
                        if d < nearest_d:
                            nearest_d = d
                            nearest_i = j
                    sf["deformable"] = cloth_frames[nearest_i]["deformable"]
                logger.info(f"Merged {len(cloth_frames)} cloth frames into state.json deformable field")
            cloth_meta.unlink()
        except Exception as exc:
            logger.warning(f"merge _cloth_frames.json failed: {exc}")
    # Generated-geometry sidecars are sampled on the live simulation timeline. Each state
    # chunk has already had playback ranges removed before reaching this
    # final merge, so only the surviving action branch receives prefixes.
    # Unlike cloth's best-effort path, malformed generated geometry is fatal: silently
    # dropping generated geometry would violate frame-exact replay.
    if merge_generated_geometry_sidecars(root, base):
        logger.info("Merged frame-exact generated geometry into state.json")
    with open(root / "state.json", "w", encoding="utf-8") as f:
        json.dump(base, f, indent=4, ensure_ascii=False)
    for fp in files:
        fp.unlink()
    logger.info(f"Merged {len(files)} files → state.json, and deleted original files.")


def merge_h5(root):
    root = Path(root)
    files = sorted(root.glob("aligned_joints_all_*.h5"), key=lambda p: int(p.stem.split("_")[-1]))

    if not files:
        raise ValueError(f"No H5 chunks found in {root}")
    dst_path = root / "aligned_joints_all.h5"
    valid_files = []  # Store files containing valid data
    empty_files = []  # Store empty files

    # First check all files, distinguish valid files and empty files
    for fp in files:
        try:
            with h5py.File(fp, "r") as src:
                if "timestamp" in src and src["timestamp"].shape[0] > 0:
                    valid_files.append(fp)
                else:
                    empty_files.append(fp)
        except Exception as e:
            logger.info(f"Error checking file {fp}: {e}")
            empty_files.append(fp)  # Files that cannot be opened are also considered empty

    # Keep invalid chunks for inspection instead of treating an empty recording as success.
    if not valid_files:
        raise ValueError(f"No valid H5 frames found in {root}")

    # Use first valid file to create target file structure
    with h5py.File(dst_path, "w") as dst:
        # Open first valid file to get structure information
        with h5py.File(valid_files[0], "r") as src:
            # ---- timestamp ----
            dtype_ts = src["timestamp"].dtype
            dst.create_dataset("timestamp", shape=(0,), maxshape=(None,), dtype=dtype_ts)

            # ---- state / action and subgroups ----
            for grp_name in ["state", "action"]:
                grp = dst.create_group(grp_name)
                src_grp = src[grp_name]
                for sub_key in src_grp.keys():
                    sub_grp = grp.create_group(sub_key)
                    # Copy attributes
                    for k, v in src_grp[sub_key].attrs.items():
                        sub_grp.attrs[k] = v
                    # Create dataset for each inner_key
                    for inner_k, dset in src_grp[sub_key].items():
                        sub_grp.create_dataset(
                            inner_k,
                            shape=(0,) + dset.shape[1:],
                            maxshape=(None,) + dset.shape[1:],
                            dtype=dset.dtype,
                            compression=dset.compression if dset.compression else None,
                        )

        # Concatenate file by file, only process valid files
        for fp in valid_files:
            with h5py.File(fp, "r") as src:
                # Check again if empty
                if src["timestamp"].shape[0] == 0:
                    empty_files.append(fp)  # If found empty, add to empty file list
                    continue

                # 1) timestamp
                ts = src["timestamp"][:]
                ds = dst["timestamp"]
                ds.resize((ds.shape[0] + ts.shape[0],))
                ds[-ts.shape[0] :] = ts

                # 2) All leaf datasets under state / action
                for grp_name in ["state", "action"]:
                    for sub_key in dst[grp_name].keys():
                        for inner_k, target_dset in dst[grp_name][sub_key].items():
                            data = src[grp_name][sub_key][inner_k][:]
                            old_len = target_dset.shape[0]
                            new_len = old_len + data.shape[0]
                            target_dset.resize((new_len,) + data.shape[1:])
                            target_dset[old_len:] = data

    # Delete all files (including valid files and empty files)
    all_files_to_delete = valid_files + empty_files
    for f in all_files_to_delete:
        try:
            f.unlink()
            logger.info(f"Deleted file: {f}")
        except Exception as e:
            logger.info(f"Error deleting file {f}: {e}")

    logger.info(f"Merged {len(valid_files)} valid files → {dst_path}")
    if empty_files:
        logger.info(f"Deleted {len(empty_files)} empty files")


def reorder_joint_state(msg, robot_name):
    current_dir = os.path.dirname(os.path.abspath(__file__))
    # Find project root directory
    project_root = current_dir
    while project_root != os.path.dirname(project_root):
        config_path = os.path.join(project_root, "config", "robot_cfg", "robot_joint_names.json")
        if os.path.exists(config_path):
            break
        project_root = os.path.dirname(project_root)
    else:
        raise FileNotFoundError("Cannot find config/robot_cfg/robot_joint_names.json")
    with open(config_path, "r") as f:
        config = json.load(f)
    target_joint_name = config[joint_state_order_key(robot_name)]["joint_state_order"]
    now_joint_name = msg.name
    now_joint_position = msg.position.tolist()
    now_joint_velocity = msg.velocity.tolist()
    now_joint_effort = msg.effort.tolist()

    name_to_index = {name: i for i, name in enumerate(now_joint_name)}
    reordered_position = []
    reordered_velocity = []
    reordered_effort = []
    for target_name in target_joint_name:
        if target_name in name_to_index:
            index = name_to_index[target_name]
            reordered_position.append(now_joint_position[index])
            reordered_velocity.append(now_joint_velocity[index])
            reordered_effort.append(now_joint_effort[index])

    return target_joint_name, reordered_position, reordered_velocity, reordered_effort


class RosExtrater:
    def __init__(self, bag_file, output_dir, task_info, is_senmatic=False, with_img=True, with_video=True):
        self.bag_file = bag_file
        self.output_dir = output_dir
        self.robot_init_position = np.array(task_info["robot_init_position"])
        self.robot_init_rotation = np.array(task_info["robot_init_rotation"])
        self.camera_info = task_info["camera_info"]
        self.robot_name = task_info["robot_name"]
        self.scene_name = task_info["scene_name"]
        self.scene_usd = task_info["scene_usd"]
        self.scene_glb = task_info.get("scene_glb", "")
        self.code_dict = task_info.get("code_dict", {})
        self.object_names = []
        self.articulated_object_names = []
        for name in task_info["object_names"]["object_prims"]:
            if name not in self.object_names:
                self.object_names.append(name)

        for name in task_info["object_names"]["articulated_object_prims"]:
            self.articulated_object_names.append(name)
        self.frame_status = task_info["frame_status"]
        self.fps = task_info["fps"]
        self.with_img = with_img
        self.with_video = with_video
        self.with_senmatic = is_senmatic
        self.light_config = task_info["light_config"]
        self.gripper_names = task_info["gripper_names"]
        self.playback_timerange = task_info["playback_timerange"]
        self.imag_file_name = []
        self.left_gripper_center_name = task_info["end_effector_center_prim_path"]["left"].split(
            "/"
        )[-1]
        self.right_gripper_center_name = task_info["end_effector_center_prim_path"]["right"].split(
            "/"
        )[-1]
        self.left_gripper_prim_name = task_info["end_effector_prim_path"]["left"].split("/")[-1]
        self.right_gripper_prim_name = task_info["end_effector_prim_path"]["right"].split("/")[-1]
        self.arm_base_prim_name = task_info["arm_base_prim_path"].split("/")[-1]

    def post_process_camera_name(self, camera_name, extra_name="", remove_name=False):
        if "G1" in self.robot_name or "G1" in self.robot_name:
            if "head" in camera_name.lower():
                camera_name = "head" + extra_name
            elif "right" in camera_name.lower():
                camera_name = "hand_right" + extra_name
            elif "left" in camera_name.lower():
                camera_name = "hand_left" + extra_name
            elif "top" in camera_name.lower():
                camera_name = "head_front_fisheye" + extra_name
            elif remove_name:
                index = camera_name.rfind("_")
                camera_name = camera_name[:index] + extra_name
        if "G2" in self.robot_name:
            if "head_front" in camera_name.lower():
                camera_name = "head" + extra_name
            elif "head_right" in camera_name.lower():
                camera_name = "head_stereo_right" + extra_name
            elif "head_left" in camera_name.lower():
                camera_name = "head_stereo_left" + extra_name
            elif "left_camera" in camera_name.lower() and "head" not in camera_name.lower():
                camera_name = "hand_left" + extra_name
            elif "right_camera" in camera_name.lower() and "head" not in camera_name.lower():
                camera_name = "hand_right" + extra_name
            elif remove_name:
                index = camera_name.rfind("_")
                camera_name = camera_name[:index] + extra_name
        if "ARX" in self.robot_name:
            if "head" in camera_name.lower():
                camera_name = "head" + extra_name
            elif "hand_left" in camera_name.lower() or (
                "left" in camera_name.lower() and "head" not in camera_name.lower()
            ):
                camera_name = "hand_left" + extra_name
            elif "hand_right" in camera_name.lower() or (
                "right" in camera_name.lower() and "head" not in camera_name.lower()
            ):
                camera_name = "hand_right" + extra_name
            elif remove_name:
                index = camera_name.rfind("_")
                camera_name = camera_name[:index] + extra_name
        if "Aloha" in self.robot_name or "aloha" in self.robot_name:
            if "head" in camera_name.lower():
                camera_name = "head" + extra_name
            elif "hand_left" in camera_name.lower() or (
                "left" in camera_name.lower() and "head" not in camera_name.lower()
            ):
                camera_name = "hand_left" + extra_name
            elif "hand_right" in camera_name.lower() or (
                "right" in camera_name.lower() and "head" not in camera_name.lower()
            ):
                camera_name = "hand_right" + extra_name
            elif remove_name:
                index = camera_name.rfind("_")
                camera_name = camera_name[:index] + extra_name
        return camera_name

    def get_objects_size_map(self, label_dict):
        self.size_map = {}
        for key, value in label_dict.items():
            if key == "time_stamp" or int(key) == 0 or int(key) == 1:
                continue
            semantic = next(iter(value.values()))
            if "background" in semantic or "robot" in semantic:
                continue
            if "barcode" in semantic:
                object_name = semantic.replace("_barcode", "").replace(",", "").strip()
                self.size_map[semantic] = (
                    self.code_dict.get(object_name, {}).get("barcode", {}).get("size", [-1, -1, -1])
                )
            elif "qrcode" in semantic:
                object_name = semantic.replace("_qrcode", "").replace(",", "").strip()
                self.size_map[semantic] = (
                    self.code_dict.get(object_name, {}).get("qrcode", {}).get("size", [-1, -1, -1])
                )
            else:
                object_name = semantic
                self.size_map[semantic] = self.code_dict.get(object_name, {}).get(
                    "size", [-1, -1, -1]
                )

    def get_part_transform_matrix_map(self, label_dict):
        self.part_transform_map = {}
        for key, value in label_dict.items():
            if key == "time_stamp" or int(key) == 0 or int(key) == 1:
                continue
            semantic = next(iter(value.values()))
            if "background" in semantic or "robot" in semantic:
                continue
            if "barcode" in semantic:
                object_name = semantic.replace("_barcode", "").replace(",", "").strip()
                self.part_transform_map[semantic] = (
                    self.code_dict.get(object_name, {})
                    .get("barcode", {})
                    .get("transform", np.eye(4))
                )
                self.part_transform_map[semantic] = np.eye(4)
            elif "qrcode" in semantic:
                object_name = semantic.replace("_qrcode", "").replace(",", "").strip()
                self.part_transform_map[semantic] = (
                    self.code_dict.get(object_name, {})
                    .get("qrcode", {})
                    .get("transform", np.eye(4))
                )

    def get_size_by_semantic(self, semantic):
        for key, value in self.size_map.items():
            if key == semantic:
                return value

    def get_part_transform_by_semantic(self, semantic):
        for key, value in self.part_transform_map.items():
            if key == semantic:
                return value

    async def dump_objects_bbox3d(self, label_dict, idx, single_frame_state, chunk_index):
        files = ["head", "hand_left", "hand_right"]
        for camera_name in files:
            result = self.segmenation_image_json[idx][camera_name]
            objects = result["objects"]
            for obj_name, obj_pose in single_frame_state["objects"].items():
                object_pose = obj_pose["pose"]
                object_size = self.get_size_by_semantic(obj_name)
                robot_base_object_pose = transform_world_axis_to_robot_axis(
                    object_pose, self.robot_init_position, self.robot_init_rotation
                )
                object_position = [
                    robot_base_object_pose[0][3],
                    robot_base_object_pose[1][3],
                    robot_base_object_pose[2][3],
                ]
                object_euler = mat2euler(
                    np.array([row[:3] for row in robot_base_object_pose[:3]]), order="xyz"
                )
                if not object_size:
                    continue
                bbox3d = {
                    "center": object_position,
                    "size": [float(x) for x in object_size],
                    "rotation": object_euler.tolist(),
                }
                group_id = get_group_id_by_semantic(label_dict, obj_name)
                for object in objects:
                    if group_id == object["id"]:
                        object["bbox3d"] = bbox3d
                        for key, value in label_dict.items():
                            if key == "time_stamp" or key == "0" or key == "1":
                                continue
                            semantic = next(iter(value.values()))
                            if obj_name in semantic:
                                if "barcode" in semantic:
                                    part_name = "barcode"
                                elif "qrcode" in semantic:
                                    part_name = "qrcode"
                                elif obj_name == semantic:
                                    continue
                                transform_matrix = self.get_part_transform_by_semantic(semantic)
                                part_pose = np.array(object_pose) @ np.array(transform_matrix)
                                part_size = self.get_size_by_semantic(semantic)
                                part_bbox = calculate_y_axis_projection(part_pose, part_size)
                                reshaped_part_bbox = change_bbox_order(
                                    part_bbox, single_frame_state, camera_name
                                )
                                bbox = world_to_robot_base(
                                    reshaped_part_bbox,
                                    pose2mat(
                                        (
                                            self.robot_init_position,
                                            quat_wxyz_to_xyzw(self.robot_init_rotation),
                                        ),
                                    ),
                                )
                                if object[part_name] is not None:
                                    object[part_name]["corners3d"] = [arr.tolist() for arr in bbox]
            file_path = (
                Path(self.output_dir) / f"camera_{chunk_index}" / str(idx) / (camera_name + ".json")
            )
            await self.json_writer.add_data(result, str(file_path))

    def generate_img_json(self, img_id, segmentation_polys, label_dict, depth_dir, file_name):
        result = {"image_id": "", "objects": [], "segmentation": []}
        result["image_id"] = str(img_id)
        for semantic in segmentation_polys.keys():
            bounding_polys = []
            for poly in segmentation_polys[semantic]["polys"]["poly"]:
                bounding_polys.append(poly)
            class_id = get_class_id_by_semantic(semantic)
            group_id = get_group_id_by_semantic(label_dict, semantic)
            bbox2d = get_polys_bounding(bounding_polys)

            entry = {"cls_id": class_id, "group_id": group_id, "polys": []}
            for index in range(len(segmentation_polys[semantic]["polys"]["poly"])):
                reshaped = (
                    segmentation_polys[semantic]["polys"]["poly"][index].astype(int).reshape(-1, 2)
                )
                poly = {
                    "hierarchy": segmentation_polys[semantic]["polys"]["hierarchy"][index],
                    "points": reshaped.astype(int).tolist(),
                }
                entry["polys"].append(poly)
            result["segmentation"].append(entry)
            if not any(key in semantic for key in ["barcode", "qrcode", "robot", "background"]):
                size = self.get_size_by_semantic(semantic)
                # get box type
                H, W, L = sorted(size)
                obj_type = "generic_box"
                if (L / W) >= 3.0 and (H / W) >= 0.4:
                    obj_type = "slender_box"
                elif (L / W) >= 3.0 and (H / W) < 0.4:
                    obj_type = "flat_long_box"
                elif max(L, W, H) / min(L, W, H) <= 1.3:
                    obj_type = "square_box"
                object = {
                    "id": group_id,
                    "type": obj_type,
                    "cls_id": class_id,
                    "bbox2d": bbox2d,
                    "occluded": False,
                    "bbox3d": None,
                    "need_flip": False,
                    "barcode": None,
                    "qrcode": None,
                }
                result["objects"].append(object)
        for semantic in segmentation_polys.keys():
            bounding_polys = []
            for poly in segmentation_polys[semantic]["polys"]["poly"]:
                bounding_polys.append(poly)
            bbox2d = get_polys_bounding(bounding_polys)
            face_orientation = ""
            if "barcode" in semantic:
                # add face_orientation
                object_name = semantic.replace("_barcode", "").replace(",", "").strip()
                face_orientation = (
                    self.code_dict.get(object_name, {}).get("barcode", {}).get("direction", "")
                )
                res = {
                    "bbox2d": bbox2d,
                    "occluded": False,
                    "corners3d": [],
                    "face_orientation": face_orientation,
                }
                change_num = -1
                for index, object in enumerate(result["objects"]):
                    semantic_body = get_semantic_by_group_id(label_dict, object["id"])
                    semantic_object_name = semantic_body.replace("_body", "")
                    if semantic_object_name in semantic:
                        change_num = index
                        break
                if change_num != -1:
                    result["objects"][change_num]["barcode"] = res
            elif "qrcode" in semantic:
                object_name = semantic.replace("_qrcode", "").replace(",", "").strip()
                face_orientation = (
                    self.code_dict.get(object_name, {}).get("qrcode", {}).get("direction", "")
                )
                res = {
                    "bbox2d": bbox2d,
                    "occluded": False,
                    "corners3d": [],
                    "face_orientation": face_orientation,
                }
                change_num = -1
                for index, object in enumerate(result["objects"]):
                    semantic_body = get_semantic_by_group_id(label_dict, object["id"])
                    if semantic_body in semantic:
                        change_num = index
                        break
                if change_num != -1:
                    result["objects"][change_num]["qrcode"] = res
        file_name = file_name.rsplit("_semantic", 1)[0]
        if img_id not in self.segmenation_image_json:
            self.segmenation_image_json[img_id] = {}
        self.segmenation_image_json[img_id][file_name] = result

    async def extract(self):
        typestore = get_typestore(Stores.ROS2_HUMBLE)
        with AnyReader([Path(self.bag_file)], default_typestore=typestore) as reader:
            executor = concurrent.futures.ProcessPoolExecutor(max_workers=os.cpu_count() or 4)
            self.json_writer = AsyncJSONWriter(
                max_queue_size=100, batch_size=10, flush_interval=2.0
            )
            await self.json_writer.start()
            pointcloud_futures = []

            self.segmenation_image_json = {}
            # organize time stamps
            time_stamps = set()
            for connection, timestamp, msg in reader.messages():
                if connection.topic == "/joint_states":
                    msg = reader.deserialize(msg, connection.msgtype)
                    if hasattr(msg, "header"):
                        current_time = (float)(msg.header.stamp.sec) + (float)(
                            msg.header.stamp.nanosec
                        ) * np.power(10.0, -9)
                        time_stamps.add(round(current_time, 4))
            time_stamps = sorted(list(time_stamps), key=lambda x: x)
            time_stamps = np.array(list(time_stamps))
            dt = 1.0 / self.fps
            first, last = time_stamps[0], time_stamps[-1]
            desired = np.arange(first, last + dt / 2, dt)
            # desired keep 4 decimal places
            desired = np.array([round(t + dt / 10, 4) for t in desired])
            temp_idx = np.searchsorted(time_stamps, desired, side="left")
            temp_idx = np.clip(temp_idx, 0, len(time_stamps) - 1)
            # Grid points beyond the last timestamp are clipped to the final
            # frame. Deduplicate indices so the last frame appears only once.
            temp_idx = np.unique(temp_idx)
            time_stamps = time_stamps[temp_idx].tolist()
            chunk_size = 1000
            chunks = [
                time_stamps[i : i + chunk_size] for i in range(0, len(time_stamps), chunk_size)
            ]
            # semantic
            label_msgs = {"hand_left": [], "hand_right": [], "head": []}
            label_dict = None
            camera_label_dict = None
            # init_image
            for chunk_index, chunk in enumerate(chunks):
                image_topics = {}
                joint_topics = {}
                tf_topics = {}
                rgb_topics = {}
                message_step = np.inf
                physics_message_step = np.inf
                img_frames = 0
                for connection in reader.connections:
                    if connection.msgtype == "sensor_msgs/msg/Image":
                        image_topics[connection.topic] = {}
                        if connection.msgcount < message_step:
                            message_step = connection.msgcount
                    elif connection.msgtype == "sensor_msgs/msg/JointState" and (
                        connection.topic == "/joint_states"
                        or str(connection.topic).startswith("/articulated/")
                        or str(connection.topic) == "/articulation_action"
                    ):
                        joint_topics[connection.topic] = {}
                        if connection.msgcount < physics_message_step:
                            physics_message_step = connection.msgcount
                    elif connection.topic == "/tf":
                        tf_topics[connection.topic] = {}
                        if connection.msgcount < physics_message_step:
                            physics_message_step = connection.msgcount
                t_start, t_end = float(chunk[0]), float(chunk[-1])
                for connection, timestamp, msg in reader.messages():
                    if connection.msgtype == "sensor_msgs/msg/Image":
                        image_msg = reader.deserialize(msg, "sensor_msgs/msg/Image")
                        current_time = (float)(image_msg.header.stamp.sec) + (float)(
                            image_msg.header.stamp.nanosec
                        ) * np.power(10.0, -9)
                        if current_time < t_start or current_time > t_end:
                            continue
                        current_time_rounded = round(current_time, 4)
                        if current_time_rounded not in image_topics[connection.topic]:
                            image_topics[connection.topic][current_time_rounded] = msg
                    elif connection.msgtype == "sensor_msgs/msg/JointState" and (
                        connection.topic == "/joint_states"
                        or str(connection.topic).startswith("/articulated/")
                        or str(connection.topic) == "/articulation_action"
                    ):
                        joint_msg = reader.deserialize(msg, "sensor_msgs/msg/JointState")
                        current_time = (float)(joint_msg.header.stamp.sec) + (float)(
                            joint_msg.header.stamp.nanosec
                        ) * np.power(10.0, -9)
                        if current_time < t_start or current_time > t_end:
                            continue
                        current_time_rounded = round(current_time, 4)
                        if current_time_rounded not in joint_topics[connection.topic]:
                            joint_topics[connection.topic][current_time_rounded] = msg
                    elif connection.topic == "/tf":
                        tf_msg = reader.deserialize(msg, "tf2_msgs/msg/TFMessage")
                        current_time = (float)(tf_msg.transforms[0].header.stamp.sec) + (float)(
                            tf_msg.transforms[0].header.stamp.nanosec
                        ) * np.power(10.0, -9)
                        if current_time < t_start or current_time > t_end:
                            continue
                        current_time_rounded = round(current_time, 4)
                        if current_time_rounded not in tf_topics[connection.topic]:
                            tf_topics[connection.topic][current_time_rounded] = msg
                    elif connection.topic == "/tf_static":
                        tf_static_msg = reader.deserialize(msg, "tf2_msgs/msg/TFMessage")
                        logger.info(tf_static_msg)
                    elif connection.msgtype == "std_msgs/msg/String":
                        lable_msg = reader.deserialize(msg, "std_msgs/msg/String").data
                        if "Left" in connection.topic:
                            label_msgs["hand_left"].append(lable_msg)
                        elif "Right" in connection.topic:
                            label_msgs["hand_right"].append(lable_msg)
                        else:
                            label_msgs["head"].append(lable_msg)
                    elif connection.msgtype == "sensor_msgs/msg/CompressedImage":
                        rgb_msg = reader.deserialize(msg, "sensor_msgs/msg/CompressedImage")
                        current_time = (float)(rgb_msg.header.stamp.sec) + (float)(
                            rgb_msg.header.stamp.nanosec
                        ) * np.power(10.0, -9)
                        file_name = rgb_msg.header.frame_id
                        file_name = self.post_process_camera_name(file_name, "_color")
                        if file_name not in rgb_topics:
                            rgb_topics[file_name] = {}
                            self.imag_file_name.append(file_name)
                        current_time_rounded = round(current_time, 4)
                        if current_time_rounded not in rgb_topics[file_name]:
                            rgb_topics[file_name][current_time_rounded] = msg
                if self.with_senmatic:
                    if label_dict is None:
                        label_dict = {}
                    label_dict, camera_label_dict = get_semantic_dict_by_msgs(
                        label_dict, label_msgs
                    )
                    self.get_objects_size_map(label_dict)
                    self.get_part_transform_matrix_map(label_dict)
                # playback range
                logger.info(f"Playback time range: {self.playback_timerange}")
                def safe_max(topics):
                    if len(topics) == 0:
                        return 0
                    return max(
                        [
                            min(topics[topic].keys(), key=lambda x: x)
                            for topic in topics
                        ]
                    )
                def safe_min(topics):
                    if len(topics) == 0:
                        return np.inf
                    return min(
                        [
                            max(topics[topic].keys(), key=lambda x: x)
                            for topic in topics
                        ]
                    )
                # Align timestamp
                start_time_stamp = max(
                    safe_max(image_topics),
                    safe_max(joint_topics),
                    safe_max(tf_topics),
                )

                end_time_stamp = min(
                    safe_min(image_topics),
                    safe_min(joint_topics),
                    safe_min(tf_topics),
                )

                # remove ts earlier than start_time_stamp and insert ts if not exist
                ts_to_remove = []
                for ts in chunk:
                    to_remove = False
                    if float(ts) < float(start_time_stamp) or float(ts) > float(end_time_stamp):
                        to_remove = True
                        ts_to_remove.append(ts)
                    for topic in image_topics:
                        ts_rounded = round(ts, 4)
                        if to_remove:
                            if ts_rounded in image_topics[topic]:
                                del image_topics[topic][ts_rounded]
                        elif ts_rounded not in image_topics[topic]:
                            image_topics[topic][ts_rounded] = None
                    for topic in rgb_topics:
                        ts_rounded = round(ts, 4)
                        if to_remove:
                            if ts_rounded in rgb_topics[topic]:
                                del rgb_topics[topic][ts_rounded]
                        elif ts_rounded not in rgb_topics[topic]:
                            rgb_topics[topic][ts_rounded] = None
                    for topic in joint_topics:
                        ts_rounded = round(ts, 4)
                        if to_remove:
                            if ts_rounded in joint_topics[topic]:
                                del joint_topics[topic][ts_rounded]
                        elif ts_rounded not in joint_topics[topic]:
                            joint_topics[topic][ts_rounded] = None
                    for topic in tf_topics:
                        ts_rounded = round(ts, 4)
                        if to_remove:
                            if ts_rounded in tf_topics[topic]:
                                del tf_topics[topic][ts_rounded]
                        elif ts_rounded not in tf_topics[topic]:
                            tf_topics[topic][ts_rounded] = None
                for ts in ts_to_remove:
                    chunk.remove(ts)

                # sort all topics
                for topic in image_topics:
                    image_topics[topic] = {
                        k: image_topics[topic][k]
                        for k in sorted(image_topics[topic], key=lambda x: x)
                    }
                for topic in rgb_topics:
                    rgb_topics[topic] = {
                        k: rgb_topics[topic][k]
                        for k in sorted(rgb_topics[topic], key=lambda x: x)
                    }
                for topic in joint_topics:
                    joint_topics[topic] = {
                        k: joint_topics[topic][k]
                        for k in sorted(joint_topics[topic], key=lambda x: x)
                    }
                for topic in tf_topics:
                    tf_topics[topic] = {
                        k: tf_topics[topic][k]
                        for k in sorted(tf_topics[topic], key=lambda x: x)
                    }

                # If the result of a certain frame is None, fill it with the value of the next frame
                for topic in image_topics:
                    for i in range(len(image_topics[topic]) - 2, -1, -1):
                        ts = list(image_topics[topic].keys())[i]
                        ts_next = list(image_topics[topic].keys())[i + 1]
                        if image_topics[topic][ts] is None:
                            image_topics[topic][ts] = image_topics[topic][ts_next]
                    # in case the last frame is none
                    last_idx = len(image_topics[topic]) - 1
                    last_ts = list(image_topics[topic].keys())[last_idx]
                    last_frame = image_topics[topic][last_ts]
                    while last_frame is None and last_idx > 0:
                        last_idx -= 1
                        last_ts = list(image_topics[topic].keys())[last_idx]
                        last_frame = image_topics[topic][last_ts]
                    for i in range(last_idx, len(image_topics[topic])):
                        ts = list(image_topics[topic].keys())[i]
                        image_topics[topic][ts] = last_frame
                for topic in rgb_topics:
                    for i in range(len(rgb_topics[topic]) - 2, -1, -1):
                        ts = list(rgb_topics[topic].keys())[i]
                        ts_next = list(rgb_topics[topic].keys())[i + 1]
                        if rgb_topics[topic][ts] is None:
                            rgb_topics[topic][ts] = rgb_topics[topic][ts_next]
                    # in case the last frame is none
                    last_idx = len(rgb_topics[topic]) - 1
                    last_ts = list(rgb_topics[topic].keys())[last_idx]
                    last_frame = rgb_topics[topic][last_ts]
                    while last_frame is None and last_idx > 0:
                        last_idx -= 1
                        last_ts = list(rgb_topics[topic].keys())[last_idx]
                        last_frame = rgb_topics[topic][last_ts]
                    for i in range(last_idx, len(rgb_topics[topic])):
                        ts = list(rgb_topics[topic].keys())[i]
                        rgb_topics[topic][ts] = last_frame
                for topic in joint_topics:
                    for i in range(len(joint_topics[topic]) - 2, -1, -1):
                        ts = list(joint_topics[topic].keys())[i]
                        ts_next = list(joint_topics[topic].keys())[i + 1]
                        if joint_topics[topic][ts] is None:
                            joint_topics[topic][ts] = joint_topics[topic][ts_next]
                    # in case the last frame is none
                    last_idx = len(joint_topics[topic]) - 1
                    last_ts = list(joint_topics[topic].keys())[last_idx]
                    last_frame = joint_topics[topic][last_ts]
                    while last_frame is None and last_idx > 0:
                        last_idx -= 1
                        last_ts = list(joint_topics[topic].keys())[last_idx]
                        last_frame = joint_topics[topic][last_ts]
                    for i in range(last_idx, len(joint_topics[topic])):
                        ts = list(joint_topics[topic].keys())[i]
                        joint_topics[topic][ts] = last_frame
                for topic in tf_topics:
                    for i in range(len(tf_topics[topic]) - 2, -1, -1):
                        ts = list(tf_topics[topic].keys())[i]
                        ts_next = list(tf_topics[topic].keys())[i + 1]
                        if tf_topics[topic][ts] is None:
                            tf_topics[topic][ts] = tf_topics[topic][ts_next]
                    # in case the last frame is none
                    last_idx = len(tf_topics[topic]) - 1
                    last_ts = list(tf_topics[topic].keys())[last_idx]
                    last_frame = tf_topics[topic][last_ts]
                    while last_frame is None and last_idx > 0:
                        last_idx -= 1
                        last_ts = list(tf_topics[topic].keys())[last_idx]
                        last_frame = tf_topics[topic][last_ts]
                    for i in range(last_idx, len(tf_topics[topic])):
                        ts = list(tf_topics[topic].keys())[i]
                        tf_topics[topic][ts] = last_frame

                result = {
                    "schema": "simubotix.agibot.com/episode/v6",
                    "scene": {
                        "name": self.scene_name,
                        "metadata": None,
                        "scene_usd": self.scene_usd,
                        "scene_glb": self.scene_glb,
                    },
                    "lights": self.light_config,
                    "objects": [],
                    "articulated_objects": [],
                    "cameras": self.camera_info,
                    "robot": {"name": self.robot_name, "metadata": None},
                    "frames": [],
                    "fps": self.fps,
                }

                if self.with_img:
                    img_frames = 1 if img_frames == 0 else img_frames
                    result["replay_factor"] = round(physics_message_step / img_frames) * 3

                for name in self.object_names:
                    result["objects"].append({"name": name.split("/")[-1], "metadata": None})
                for name in self.articulated_object_names:
                    result["articulated_objects"].append(
                        {"name": name.split("/")[-1], "metadata": None}
                    )
                state_info = {"timestamp": []}
                episode_state = {
                    "joint": {
                        "effort": [],
                        "position": [],
                        "velocity": [],
                        "current_value": [],
                    },
                    "joint_action": {
                        "effort": [],
                        "position": [],
                        "velocity": [],
                        "current_value": [],
                    },
                    "end": {
                        "velocity": [],
                        "angular": [],
                        "position": [],
                        "orientation": [],
                        "arm_position": [],
                        "arm_orientation": [],
                        "wrench": [],
                    },
                    "effector": {"force": [], "position": [], "index": []},
                }
                attr_names = {
                    "joint": [],
                    "end": ["left", "right"],
                    "effector": [],
                    "robot": [self.robot_name],
                }
                robot_info = {
                    "position": [],
                    "orientation": [],
                    "position_drift": [],
                    "orientation_drift": [],
                    "velocity": [],
                }

                def in_playback_time(t, pb_range):
                    for subrange in pb_range:
                        if t >= subrange[0] and t <= subrange[1]:
                            return True
                    return False

                pic_idx = -1

                for idx, ts in enumerate(chunk):
                    if self.with_img:
                        if in_playback_time(ts, self.playback_timerange):
                            continue
                        pic_idx += 1
                        depth_dir = self.output_dir + f"/camera_{chunk_index}/{pic_idx}"
                        rgb_dir = self.output_dir + f"/camera_{chunk_index}/{pic_idx}"
                        os.makedirs(depth_dir, exist_ok=True)
                        os.makedirs(rgb_dir, exist_ok=True)
                        stamp = {}

                        depth_image_paths = {}
                        rgb_image_paths = {}

                        ts_rounded = round(ts, 4)
                        for key in image_topics:
                            try:
                                msg = reader.deserialize(
                                    image_topics[key][ts_rounded], "sensor_msgs/msg/Image"
                                )
                            except Exception:
                                logger.info(f"❌ Error key={key} ts={ts}")
                                continue
                            file_name = key.split("/")[-1]
                            stamp[file_name] = (float)(msg.header.stamp.sec) + (float)(
                                msg.header.stamp.nanosec
                            ) * np.power(10.0, -9)
                            if "genie_sim" in key or True:
                                if "depth" in file_name:
                                    if "head" in file_name.lower():
                                        img = message_to_cvimage(msg, "32FC1") * 1000
                                    else:
                                        img = message_to_cvimage(msg, "32FC1") * 10000
                                    file_name = self.post_process_camera_name(file_name, "_depth")
                                    file_path = f"{depth_dir}/{file_name}.png"
                                    depth_image_paths[file_name] = file_path
                                    cv2.imwrite(
                                        file_path,
                                        img.astype(np.uint16),
                                    )
                                    self.imag_file_name.append(file_name)
                                elif "semantic" in file_name:
                                    img = message_to_cvimage(msg, "32FC1")
                                    file_name = self.post_process_camera_name(
                                        file_name, "_semantic"
                                    )
                                    colored_img, segmentation_polys = label_to_color(
                                        img,
                                        label_dict,
                                        depth_dir,
                                        file_name,
                                        camera_label_dict,
                                    )
                                    self.generate_img_json(
                                        idx,
                                        segmentation_polys,
                                        label_dict,
                                        depth_dir,
                                        file_name,
                                    )
                                    if colored_img is not None:
                                        cv2.imwrite(
                                            depth_dir + "/{}.png".format(file_name),
                                            colored_img,
                                        )
                                else:
                                    img = message_to_cvimage(msg, "bgr8")
                                    file_name = self.post_process_camera_name(file_name, "_color")
                                    file_path = f"{rgb_dir}/{file_name}.jpg"
                                    rgb_image_paths[file_name] = file_path
                                    cv2.imwrite(file_path, img)
                                    self.imag_file_name.append(file_name)

                        ts_rounded = round(ts, 4)
                        for key in rgb_topics:
                            try:
                                msg = reader.deserialize(
                                    rgb_topics[key][ts_rounded],
                                    "sensor_msgs/msg/CompressedImage",
                                )
                            except Exception:
                                logger.info(f"❌ Error key={key} ts={ts}")
                                continue
                            file_name = key.split("/")[-1]
                            stamp[file_name] = (float)(msg.header.stamp.sec) + (float)(
                                msg.header.stamp.nanosec
                            ) * np.power(10.0, -9)
                            img = message_to_cvimage(msg, "bgr8")  # change encoding type if needed
                            cv2.imwrite(rgb_dir + "/{}.jpg".format(file_name), img)
                        if len(rgb_topics) > 0:
                            min_value = min(stamp.values())
                            for key in stamp:
                                stamp[key] = min_value
                            with open(rgb_dir + "/time_stamp.json", "w", encoding="utf-8") as f:
                                json.dump(stamp, f, indent=4)

                    single_frame_state = {
                        "objects": {},
                        "articulated_object": {},
                        "cameras": {},
                        "ee": {},
                        "ee_center": {},
                        "robot": {},
                    }
                    skip_frame = False
                    ts_rounded = round(ts, 4)
                    for key in joint_topics:
                        if key == "/joint_states":
                            msg = reader.deserialize(
                                joint_topics[key][ts_rounded], "sensor_msgs/msg/JointState"
                            )
                            joint_timestamp = (float)(msg.header.stamp.sec) + (float)(
                                msg.header.stamp.nanosec
                            ) * np.power(10.0, -9)
                            msg_name, msg_position, msg_velocity, msg_effort = reorder_joint_state(
                                msg, self.robot_name
                            )
                            single_joint_state_info = {
                                "joint_name": msg_name,
                                "joint_position": msg_position,
                                "joint_velocity": msg_velocity,
                                "joint_effort": msg_effort,
                            }
                        elif key == "/articulation_action":
                            msg = reader.deserialize(
                                joint_topics[key][ts_rounded], "sensor_msgs/msg/JointState"
                            )
                            joint_timestamp = (float)(msg.header.stamp.sec) + (float)(
                                msg.header.stamp.nanosec
                            ) * np.power(10.0, -9)
                            msg_name, msg_position, msg_velocity, msg_effort = reorder_joint_state(
                                msg, self.robot_name
                            )
                            single_joint_action_info = {
                                "joint_name": msg_name,
                                "joint_position": msg_position,
                                "joint_velocity": msg_velocity,
                                "joint_effort": msg_effort,
                            }
                        else:
                            msg = reader.deserialize(
                                joint_topics[key][ts_rounded], "sensor_msgs/msg/JointState"
                            )
                            joint_timestamp = (float)(msg.header.stamp.sec) + (float)(
                                msg.header.stamp.nanosec
                            ) * np.power(10.0, -9)
                            single_frame_state["articulated_object"][key.split("/")[-1]] = {
                                "joints": {
                                    "joint_name": msg.name,
                                    "joint_position": msg.position.tolist(),
                                    "joint_velocity": msg.velocity.tolist(),
                                    "joint_effort": msg.effort.tolist(),
                                }
                            }
                        if in_playback_time(ts, self.playback_timerange):
                            skip_frame = True
                            break
                    if skip_frame:
                        logger.warning(f"Skip frame at {ts}")
                        continue
                    single_frame_state["time_stamp"] = ts
                    frame_idx = -1
                    if len(self.frame_status) > 0:
                        if joint_timestamp < self.frame_status[0]["time_stamp"]:
                            value = self.frame_status[0]["frame_state"]
                        elif joint_timestamp >= self.frame_status[-1]["time_stamp"]:
                            value = self.frame_status[-1]["frame_state"]
                        else:
                            while joint_timestamp < self.frame_status[frame_idx]["time_stamp"]:
                                frame_idx -= 1
                                value = self.frame_status[frame_idx]["frame_state"]
                        single_frame_state["frame_state"] = value
                    single_frame_state["robot"]["joints"] = single_joint_state_info
                    single_frame_state["robot"]["joints_action"] = single_joint_action_info
                    single_ee_info_r = {
                        "time_stamp": 0,
                        "position": np.zeros(3),
                        "rotation": np.array([1.0, 0.0, 0.0, 0.0]),
                    }
                    single_ee_info_l = {
                        "time_stamp": 0,
                        "position": np.zeros(3),
                        "rotation": np.array([1.0, 0.0, 0.0, 0.0]),
                    }
                    camera_poses = {}
                    point_cloud_cameras = []
                    ts_rounded = round(ts, 4)
                    for key in tf_topics:
                        msg = reader.deserialize(tf_topics[key][ts_rounded], "tf2_msgs/msg/TFMessage")
                        for transform in msg.transforms:
                            position = np.array(
                                [
                                    transform.transform.translation.x,
                                    transform.transform.translation.y,
                                    transform.transform.translation.z,
                                ]
                            )
                            # for internal use, the quaternion is in the wxyz format
                            rotation = np.array(
                                [
                                    transform.transform.rotation.w,
                                    transform.transform.rotation.x,
                                    transform.transform.rotation.y,
                                    transform.transform.rotation.z,
                                ]
                            )
                            if "world" == transform.header.frame_id:
                                if self.right_gripper_prim_name in transform.child_frame_id:
                                    single_ee_info_r = {
                                        "time_stamp": (float)(transform.header.stamp.sec)
                                        + (float)(transform.header.stamp.nanosec)
                                        * np.power(10.0, -9),
                                        "position": position,
                                        "rotation": rotation,
                                    }
                                    single_frame_state["ee"]["right"] = {
                                        "pose": (
                                            pose2mat(
                                                (position, quat_wxyz_to_xyzw(rotation))
                                            ).tolist()
                                        )
                                    }
                                elif self.left_gripper_prim_name in transform.child_frame_id:
                                    single_ee_info_l = {
                                        "time_stamp": (float)(transform.header.stamp.sec)
                                        + (float)(transform.header.stamp.nanosec)
                                        * np.power(10.0, -9),
                                        "position": position,
                                        "rotation": rotation,
                                    }
                                    single_frame_state["ee"]["left"] = {
                                        "pose": (
                                            pose2mat(
                                                (position, quat_wxyz_to_xyzw(rotation))
                                            ).tolist()
                                        )
                                    }
                                elif self.right_gripper_center_name in transform.child_frame_id:
                                    single_frame_state["ee_center"]["right"] = {
                                        "pose": (
                                            pose2mat(
                                                (position, quat_wxyz_to_xyzw(rotation))
                                            ).tolist()
                                        )
                                    }
                                elif self.left_gripper_center_name in transform.child_frame_id:
                                    single_frame_state["ee_center"]["left"] = {
                                        "pose": (
                                            pose2mat(
                                                (position, quat_wxyz_to_xyzw(rotation))
                                            ).tolist()
                                        )
                                    }
                                elif (
                                    "camera" in transform.child_frame_id.lower()
                                    or "fisheye" in transform.child_frame_id.lower()
                                ):
                                    rotation_x_180 = np.array(
                                        [
                                            [1.0, 0.0, 0.0, 0],
                                            [0.0, -1.0, 0.0, 0],
                                            [0.0, 0.0, -1.0, 0],
                                            [0, 0, 0, 1],
                                        ]
                                    )
                                    camera_key = self.post_process_camera_name(
                                        transform.child_frame_id
                                    )
                                    camera_poses[camera_key] = pose2mat(
                                        (position, quat_wxyz_to_xyzw(rotation))
                                    )
                                    if (
                                        self.with_senmatic
                                        and camera_key in depth_image_paths
                                        and camera_key in rgb_image_paths
                                    ):
                                        point_cloud_cameras.append(camera_key)
                                    single_frame_state["cameras"][camera_key] = {
                                        "pose": (
                                            pose2mat((position, quat_wxyz_to_xyzw(rotation)))
                                            @ rotation_x_180
                                        ).tolist()
                                    }
                                elif "link" not in transform.child_frame_id:
                                    single_frame_state["objects"][transform.child_frame_id] = {
                                        "pose": pose2mat(
                                            (position, quat_wxyz_to_xyzw(rotation))
                                        ).tolist()
                                    }
                                elif "base_link" == transform.child_frame_id:

                                    single_frame_state["robot"]["pose"] = pose2mat(
                                        (position, quat_wxyz_to_xyzw(rotation))
                                    ).tolist()
                                elif self.arm_base_prim_name in transform.child_frame_id:
                                    single_frame_state["robot"]["arm_base_pose"] = pose2mat(
                                        (position, quat_wxyz_to_xyzw(rotation))
                                    ).tolist()
                    if "robot" in single_frame_state and "pose" not in single_frame_state["robot"]:
                        single_frame_state["robot"]["pose"] = pose2mat(
                            (self.robot_init_position, quat_wxyz_to_xyzw(self.robot_init_rotation))
                        ).tolist()
                    if (
                        "robot" in single_frame_state
                        and "arm_base_pose" not in single_frame_state["robot"]
                    ):
                        single_frame_state["robot"]["arm_base_pose"] = pose2mat(
                            (self.robot_init_position, quat_wxyz_to_xyzw(self.robot_init_rotation))
                        ).tolist()
                    for camera_key in point_cloud_cameras:
                        future = executor.submit(
                            generate_pointcloud,
                            depth_dir,
                            camera_key,
                            self.robot_init_position,
                            self.robot_init_rotation,
                            self.camera_info,
                            depth_image_paths[camera_key],
                            rgb_image_paths[camera_key],
                            camera_poses[camera_key],
                        )
                        pointcloud_futures.append(future)

                    if self.with_senmatic:
                        await self.dump_objects_bbox3d(
                            label_dict,
                            idx,
                            single_frame_state,
                            chunk_index,
                        )
                    result["frames"].append(single_frame_state)
                    # align hdf5
                    state_info["timestamp"].append(joint_timestamp)
                    episode_state["joint"]["position"].append(
                        single_joint_state_info["joint_position"]
                    )
                    episode_state["joint"]["velocity"].append(
                        single_joint_state_info["joint_velocity"]
                    )
                    episode_state["joint"]["effort"].append(single_joint_state_info["joint_effort"])
                    episode_state["joint_action"]["position"].append(
                        single_joint_action_info["joint_position"]
                    )
                    episode_state["joint_action"]["velocity"].append(
                        single_joint_action_info["joint_velocity"]
                    )
                    episode_state["joint_action"]["effort"].append(
                        single_joint_action_info["joint_effort"]
                    )
                    if not attr_names["joint"]:
                        attr_names["joint"] = single_joint_state_info["joint_name"]
                    # collect ee pose in robot frame
                    l_ee_world_pose = pose2mat(
                        (
                            single_ee_info_l["position"],
                            quat_wxyz_to_xyzw(single_ee_info_l["rotation"]),
                        )
                    )
                    r_ee_world_pose = pose2mat(
                        (
                            single_ee_info_r["position"],
                            quat_wxyz_to_xyzw(single_ee_info_r["rotation"]),
                        )
                    )
                    world_to_robot = np.linalg.inv(np.array(single_frame_state["robot"]["pose"]))
                    l_ee_robot_pose = world_to_robot @ l_ee_world_pose
                    r_ee_robot_pose = world_to_robot @ r_ee_world_pose
                    episode_state["end"]["position"].append(
                        [l_ee_robot_pose[:3, 3], r_ee_robot_pose[:3, 3]]
                    )
                    l_ee_robot_quaternion = mat2quat(l_ee_robot_pose[:3, :3])
                    r_ee_robot_quaternion = mat2quat(r_ee_robot_pose[:3, :3])
                    episode_state["end"]["orientation"].append(
                        [l_ee_robot_quaternion, r_ee_robot_quaternion]
                    )
                    # record end effector pose in arm base frame
                    arm_base_pose = np.array(single_frame_state["robot"]["arm_base_pose"])
                    wolrd_to_arm_base = np.linalg.inv(arm_base_pose)
                    l_ee_arm_base_pose = wolrd_to_arm_base @ l_ee_world_pose
                    r_ee_arm_base_pose = wolrd_to_arm_base @ r_ee_world_pose
                    episode_state["end"]["arm_position"].append(
                        [l_ee_arm_base_pose[:3, 3], r_ee_arm_base_pose[:3, 3]]
                    )
                    l_ee_arm_base_quaternion = mat2quat(l_ee_arm_base_pose[:3, :3])
                    r_ee_arm_base_quaternion = mat2quat(r_ee_arm_base_pose[:3, :3])
                    episode_state["end"]["arm_orientation"].append(
                        [l_ee_arm_base_quaternion, r_ee_arm_base_quaternion]
                    )

                    episode_state["effector"]["index"].append(idx)
                    episode_state["effector"]["force"].append(0)
                    if not attr_names["effector"]:
                        attr_names["effector"] = ["left", "right"]
                    robot_info["position"].append(self.robot_init_position)
                    robot_info["orientation"].append(quat_wxyz_to_xyzw(self.robot_init_rotation))
                    robot_info["orientation_drift"].append([0, 0, 0, 1])
                    robot_info["position_drift"].append([0, 0, 0])
                    robot_info["velocity"].append(0.0)

                _drop_playback_boundary_artifacts(
                    result["frames"],
                    state_info["timestamp"],
                    episode_state,
                    robot_info,
                    self.playback_timerange,
                )

                state_info["state"] = {
                    "joint": episode_state["joint"],
                    "end": episode_state["end"],
                    "effector": episode_state["effector"],
                }
                state_info["action"] = {
                    "joint": episode_state["joint_action"],
                    "end": episode_state["end"],
                    "effector": episode_state["effector"],
                }
                state_info["state"]["robot"] = {
                    "position": robot_info["position"],
                    "orientation": robot_info["orientation"],
                    "position_drift": robot_info["position_drift"],
                    "orientation_drift": robot_info["orientation_drift"],
                }
                state_info["action"]["robot"] = {
                    "velocity": robot_info["velocity"],
                    "orientation": robot_info["orientation"],
                }

                # Layer A derives G2/G1 geometry in raw H5 for the converter.
                # Older recordings use h5_post_process as a fallback. Skip
                # incomplete derived values after any calculation error.
                if "ARX" not in self.robot_name and "Aloha" not in self.robot_name:
                    try:
                        if "G2_crsB" in self.robot_name:
                            _urdf = os.path.join(project_root, "config", "robot_cfg", "G2", "G2_crsB_90D_from_usd.urdf")
                        elif "G2" in self.robot_name:
                            _urdf = os.path.join(project_root, "config", "robot_cfg", "G2", "G2_omnipicker_from_usd.urdf")
                        else:
                            _urdf = None  # Preserve G1's historical identity refpose.
                        _frames = result["frames"]
                        _robot_pose = [fr["robot"]["pose"] for fr in _frames]
                        _eec_l = [fr["ee_center"]["left"]["pose"] for fr in _frames]
                        _eec_r = [fr["ee_center"]["right"]["pose"] for fr in _frames]
                        _act_joints = state_info["action"]["joint"]["position"]
                        _eff_pos, _eff_ori, _refpose = compute_raw_derive_arrays(
                            _robot_pose, _eec_l, _eec_r, _act_joints, attr_names["joint"], _urdf
                        )
                        # Separate shared state/end and action/end dictionaries
                        # before writing effector and reference-pose fields.
                        state_info["action"]["end"] = dict(state_info["action"]["end"])
                        state_info["state"]["end"]["effector_position"] = _eff_pos
                        state_info["state"]["end"]["effector_orientation"] = _eff_ori
                        state_info["action"]["end"]["refpose_orientation"] = _refpose
                    except Exception as e:
                        logger.warning("raw derive fields skipped (chunk %s): %s", chunk_index, e)

                with h5py.File(
                    self.output_dir + f"/aligned_joints_all_{chunk_index}.h5", "w"
                ) as hdf:
                    hdf.create_dataset(
                        "timestamp",
                        data=np.array(state_info["timestamp"], dtype="float32"),
                    )
                    state_group = hdf.create_group("state")
                    for state_key, state_value in state_info["state"].items():
                        group = state_group.create_group(state_key)
                        if state_key == "joint":
                            group.attrs["name"] = attr_names["joint"]
                        elif state_key == "end":
                            group.attrs["name"] = attr_names["end"]
                        elif state_key == "effector":
                            group.attrs["name"] = attr_names["effector"]
                            group.attrs["category"] = ["continuous"]
                        elif state_key == "robot":
                            group.attrs["name"] = attr_names["robot"]
                        for inner_key, value in state_value.items():
                            if isinstance(value, (int, float, bool)):
                                dataset = group.create_dataset(inner_key, data=value)
                            elif isinstance(value, str):
                                dataset = group.create_dataset(inner_key, data=np.string_(value))
                            elif isinstance(value, list):
                                dataset = group.create_dataset(
                                    inner_key, data=np.array(value, dtype="float32")
                                )

                    state_group_1 = hdf.create_group("action")
                    for state_key, state_value in state_info["action"].items():
                        group = state_group_1.create_group(state_key)
                        if state_key == "joint":
                            group.attrs["name"] = attr_names["joint"]
                        elif state_key == "end":
                            group.attrs["name"] = attr_names["end"]
                        elif state_key == "effector":
                            group.attrs["name"] = attr_names["effector"]
                            group.attrs["category"] = ["continuous"]
                        elif state_key == "robot":
                            group.attrs["name"] = attr_names["robot"]
                        for inner_key, value in state_value.items():
                            if isinstance(value, (int, float, bool)):
                                dataset = group.create_dataset(inner_key, data=value)
                            elif isinstance(value, str):
                                dataset = group.create_dataset(inner_key, data=np.string_(value))
                            elif isinstance(value, list):
                                dataset = group.create_dataset(
                                    inner_key, data=np.array(value, dtype="float32")
                                )
                if label_dict:
                    lable_result = []
                    for key, value in label_dict.items():
                        if key != "1" and key != "time_stamp":
                            idx = (int)(key) - 1
                            if idx < 0:
                                idx = 0
                            value["id"] = idx
                            lable_result.append(value)
                    result["semantic_lables"] = lable_result

                state_out_dir = self.output_dir + f"/state_{chunk_index}.json"
                with open(state_out_dir, "w", encoding="utf-8") as f:
                    json.dump(result, f, indent=4)
                logger.info(f"State file saved to {state_out_dir}")

            await self.json_writer.stop()
            try:
                if "pointcloud_futures" in locals() and len(pointcloud_futures) > 0:
                    logger.info(
                        f"Waiting for {len(pointcloud_futures)} pointcloud tasks to finish..."
                    )
                    concurrent.futures.wait(pointcloud_futures)
                    for f in pointcloud_futures:
                        try:
                            f.result()
                        except Exception as e:
                            logger.error(f"Pointcloud task failed: {e}")
            except Exception as e:
                logger.error(f"Error while waiting pointcloud futures: {e}")

            def delete_db3_files(directory):
                for file in Path(directory).rglob("*.db3"):
                    try:
                        file.unlink()
                        logger.info(f"Delete file: {file}")
                    except OSError as e:
                        logger.error(f"Delete file failed: {file}: {e}")

            def delete_mcap_files(directory):
                for file in Path(directory).rglob("*.mcap"):
                    try:
                        file.unlink()
                        logger.info(f"Delete file: {file}")
                    except OSError as e:
                        logger.error(f"Delete file failed: {file}: {e}")

            # if self.with_img:
            #     delete_db3_files(self.output_dir)
            #     delete_mcap_files(self.output_dir)
            merge_camera(self.output_dir)
            check_camera(self.output_dir)
            merge_state_json(self.output_dir)
            merge_h5(self.output_dir)

            if self.with_video:
                try:
                    logger.info(self.output_dir)
                    file_name = self.output_dir.split("/")[-1] + "_0"
                    if not os.path.exists(os.path.join(self.output_dir, "observations", "videos")):
                        os.makedirs(os.path.join(self.output_dir, "observations", "videos"))
                    for image_file in list(set(self.imag_file_name)):
                        camera_type = "png" if "depth" in image_file else "jpg"
                        if "depth" in image_file:
                            # Use lossless PNG encoding for depth videos
                            subprocess.run(
                                [
                                    "ffmpeg",
                                    "-y",
                                    "-framerate",
                                    "30",
                                    "-i",
                                    f"{self.output_dir}/camera/%d/{image_file}.{camera_type}",
                                    "-c:v",
                                    "png",
                                    "-pix_fmt",
                                    "gray16le",
                                    "-r",
                                    "30",
                                    "-movflags",
                                    "+faststart",
                                    f"{self.output_dir}/observations/videos/{image_file}.mp4",
                                ],
                                check=True,
                                capture_output=True,
                            )
                        else:
                            # Use compressed encoding for RGB videos
                            subprocess.run(
                                [
                                    "ffmpeg",
                                    "-y",
                                    "-f",
                                    "image2",
                                    "-threads",
                                    "4",
                                    "-r",
                                    "30",
                                    "-i",
                                    f"{self.output_dir}/camera/%d/{image_file}.{camera_type}",
                                    "-vcodec",
                                    "libx265",
                                    "-pix_fmt",
                                    "yuv420p",
                                    "-keyint_min",
                                    "8",
                                    "-sc_threshold",
                                    "0",
                                    "-vf",
                                    "setpts=N/(30*TB)",
                                    "-bf",
                                    "0",
                                    "-crf",
                                    "24",
                                    "-g",
                                    "8",
                                    f"{self.output_dir}/observations/videos/{image_file}.mp4",
                                ],
                                check=True,
                                capture_output=True,
                            )
                    logger.info(f"Video file saved to {self.output_dir}")
                    # subprocess.run(["rm", "-Rf", f"{self.output_dir}/{file_name}.db3"])
                    logger.info("Successfully transfer h264")
                except subprocess.CalledProcessError as e:
                    logger.error(f"Error removing file: {e}")
                    sys.exit(1)
                
                #remove camera directory
                shutil.rmtree(os.path.join(self.output_dir, "camera"))


if __name__ == "__main__":
    input_dir = ""
    output_dir = ""
    with open(f"{input_dir}/recording_info.json", "r") as f:
        task_info = json.load(f)
    ros_extrater = RosExtrater(
        bag_file=input_dir,
        output_dir=output_dir,
        task_info=task_info,
    )
    # ros_extrater.extract()
    asyncio.run(ros_extrater.extract())
