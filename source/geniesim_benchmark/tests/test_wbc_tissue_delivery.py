# Copyright (c) 2023-2026, AgiBot Inc. All Rights Reserved.
# License: Mozilla Public License, Version 2.0
"""Delivery credit belongs to the tissue boxes still supported at arrival."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from geniesim_benchmark.plugins.ader.action import action_parsing
from geniesim_benchmark.plugins.ader.action.custom.tissue_delivery import measure_support
from geniesim_benchmark.plugins.ader.ader_base import AderEnv, AderParams, AderTask
from geniesim_benchmark.plugins.output_system.eval_utils import TaskEvaluation

CONFIG = Path(action_parsing.__file__).resolve().parents[3] / "benchmark/config"
TRAY = "benchmark_delivery_plate_000"
BOXES = ("benchmark_tissue_000", "benchmark_tissue_000_01")


def tissue(x=0.0, gap=0.004):
    pose = np.eye(4)
    pose[:3, 3] = [x, -0.01347 + 0.027675 + gap, 0]
    return pose


@pytest.mark.parametrize("scale", [0.7, 0.8, 0.9, 1.0, 1.1, 1.2])
def test_recessed_support_in_moving_scaled_frame(scale):
    tray = np.eye(4)
    tray[:3, :3] = np.array([[0, 0, 1], [0.8, -0.6, 0], [0.6, 0.8, 0]]) * scale
    tray[:3, 3] = [-0.38, -1.5, 0.86]
    for x, gap, valid in [
        (0.0, 0.004, True),
        (0.0, 0.009, False),
        (0.0, -0.009, False),
        (0.0, 0.030, False),
        (0.137, 0.0, True),
        (0.138, 0.0, False),
    ]:
        assert measure_support(tray, tray @ tissue(x, gap), 0.8)["pass"] is valid


@pytest.mark.parametrize("instance", range(10))
@pytest.mark.parametrize("lost,expected", [(0, 1.0), (1, 0.56), (2, 0.32)])
def test_delivery_scored_once_at_arrival(monkeypatch, instance, lost, expected):
    monkeypatch.setattr(action_parsing, "system_utils", SimpleNamespace(benchmark_conf_path=lambda: str(CONFIG)))
    api = SimpleNamespace()
    env = AderEnv(api, AderParams())
    env.init_task_config = {"sub_task_name": "sending_food", "scene": {"scene_instance_id": instance}}
    env.current_step = env.policy_dispatch_count = 0
    env.task = AderTask(env, CONFIG)
    env.task.current_episode_id = 0
    env.task.instructions = [""]
    env.task.do_action_parsing(env)
    tray = np.eye(4)
    poses = {TRAY: tray, BOXES[0]: tissue(-0.07), BOXES[1]: tissue(0.07)}
    base = [0, 0, 0]
    api.get_obj_world_pose = lambda path: (base, [1, 0, 0, 0])
    api.get_obj_world_pose_matrix = lambda path: tray.copy()
    api.get_obj_world_transform_matrix = lambda path: poses[Path(path).name]
    action = env.execute_action
    action.start()

    def tick():
        env.current_step += 30
        env.policy_dispatch_count += 1
        action.update(1.0)

    for pose in poses.values():
        pose[2, 3] += 0.1
    tick()
    tick()
    items = [row["acion_obj"] for row in env.task.task_progress if row["class_name"] == "Ontop"]
    assert len(items) == 2
    assert all(item.is_running() and not item.delivery_snapshot for item in items)
    base[:] = [-0.40, -1.60, 0.0]
    for pose in poses.values():
        pose[:3, 3] += base
    for name in BOXES[:lost]:
        poses[name][1, 3] -= 0.2
    tick()
    assert all(item.progress_info["DELIVERY"]["step"] == env.current_step for item in items)
    # Later movement cannot supply delivery evidence from a different frame.
    for name in BOXES[:lost]:
        poses[name][1, 3] += 0.2
    if action.is_running():
        tick()
        action.stop()
    report = TaskEvaluation(task_name="sending_food_g2_90d", sub_task_name="sending_food")
    report.update_progress(env.task.task_progress)
    report.summarize_scores()
    scores = report.result["scores"]
    assert [row["score"] for row in scores["STEPS"]] == [1, 1, int(lost < 1), int(lost < 2)]
    assert scores["E2E"] == int(not lost)
    assert scores["POLICY_BUDGET_WEIGHTED"] == pytest.approx(expected)


def test_inverted_tissue_below_the_floor_has_no_support():
    pose = tissue()
    pose[1, 1] = pose[2, 2] = -1
    pose[1, 3] -= 2 * 0.027675
    assert not measure_support(np.eye(4), pose, 0.8)["pass"]


@pytest.mark.parametrize("gap,expected", [(0.015, True), (-0.026, False)])
def test_unrelated_ontop_keeps_aabb_rule(gap, expected):
    boxes = {"surface": [0, 0, 0, 1, 1, 1], "item": [0, 0, 1 + gap, 1, 1, 1.5 + gap]}
    api = SimpleNamespace(get_obj_aabb=lambda path: boxes[Path(path).name])
    env = AderEnv(api, AderParams())
    env.init_task_config = {"sub_task_name": "other"}
    env.task = AderTask(env, "")
    env.task.task_progress = []
    group = action_parsing.parse_action(
        {"ActionSetWaitAll": [{"Ontop": "item|surface|active|0.8"}]}, env.task.task_progress, env
    )
    group.start()
    assert group.is_finished() is expected
