# Copyright (c) 2023-2026, AgiBot Inc. All Rights Reserved.
# License: Mozilla Public License, Version 2.0
"""Exercise the production episode loops and checker tree without starting Kit."""

import ast
import copy
import json
from pathlib import Path
import time
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

from geniesim_benchmark.benchmark.terminal_validation import TerminalValidation
from geniesim_benchmark.plugins.ader.action.action_parsing import parse_action
from geniesim_benchmark.plugins.ader.ader_base import AderEnv, AderParams, AderTask
from geniesim_benchmark.plugins.output_system.policy_budget import configured_scoring_action

BASE = Path(__file__).resolve().parents[1] / "src/geniesim_benchmark/benchmark"
TASK = "keyboard_keycap_swap_g2_omnipicker"


def methods(file, name, *names):
    # These modules import Isaac at module scope. Bind only their production
    # methods, as in test_no_action_termination.
    tree = ast.parse((BASE / file).read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)
    cls.bases = []
    cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names]
    for fn in cls.body:
        for arg in fn.args.args:
            arg.annotation = None
        fn.returns = None
    scope = dict(
        _CHUNK_STEPS=30,
        PhysicsDivergence=RuntimeError,
        InferenceUnavailableError=ConnectionError,
        InferenceServiceError=OSError,
        TerminalValidation=TerminalValidation,
        copy=copy,
        time=time,
        logger=Mock(),
        get_hook_callbacks=lambda _: ([], [], [], []),
        system_utils=Mock(),
    )
    exec(compile(ast.Module(body=[cls], type_ignores=[]), file, "exec"), scope)
    return scope[name]


Runner = methods(
    "task_benchmark.py",
    "TaskBenchmark",
    "_run_terminal_validation",
    "_is_final_action",
    "_finalize_no_action_episode",
    "evaluate_episode",
    "_run_sync_episode",
)
Pi = methods("envs/pi_env.py", "PiEnv", "step", "_terminal_observation", "finish_on_current_frame")
Vec = methods("envs/vec_env.py", "BenchmarkVecEnv", "_batch_read_obs_and_eval", "all_done", "get_env")


def scene(count=5, offset=0):
    clock = NS(current_time=0.0)
    api = NS(ui_builder=NS(my_world=clock), check_physics=lambda: None, read_terminal_frame=lambda f, *a: f(*a))
    env = AderEnv(api, AderParams())
    env.init_task_config = {"sub_task_name": TASK}
    env.task = AderTask(env, "")
    env.task.task_progress = []
    env.task.step = lambda e: None
    env.current_step = env.policy_dispatch_count = 0
    problem = json.loads((BASE / "config/llm_task" / TASK / "0/problems.json").read_text())["problem1"]
    stage = configured_scoring_action(problem)["ActionList"][2]
    env.execute_action = parse_action(stage, env.task.task_progress, env)
    check, guard = env.execute_action.stage._actions
    env.pos = check.target_rel_pos.copy()
    api.get_obj_world_pose = lambda path: (env.pos if path.endswith("/body") else np.zeros(3), check.target_quat)
    env.do_eval_action()
    for _ in range(count - 2):
        env.current_step += 30
        clock.current_time += 1
        env.action_update()
    env.current_step += 30 + offset
    clock.current_time += 1
    env.finish_on_current_frame = Pi.finish_on_current_frame.__get__(env)
    env._terminal_observation = Pi._terminal_observation.__get__(env)
    env.get_observation = lambda **kw: {}
    env.set_infer_status = lambda value: setattr(env, "need_infer", value)
    env.set_depth_status = lambda value: None
    env.need_infer = env.settle_due = env._free_base = False
    env.reset = lambda: {}
    env.do_eval_action = lambda: None
    env.get_camera_gen_config = lambda: {}
    env.task.get_instruction = lambda: ["Swap"]
    env.task.get_instruction_segments = lambda: []
    return env, check, guard, clock


def runner(env):
    owner = Runner()
    owner.env = env
    owner.data_courier = NS(loop_ok=lambda: True, sleep=lambda: None)
    owner.args = NS(interactive=False, preview=False, pause_physics_during_inference=False, record=False)
    owner.api_core = Mock(physics_guard=None, physics_faulted=False, physics_paused=False)
    owner.task_mode = "infer"
    return owner


@pytest.mark.parametrize("count,offset,expected", [(5, 0, 300), (9, 7, 173), (14, 0, 30), (15, 0, 0)])
@pytest.mark.parametrize("no_action", [True, False])
def test_single_terminal_window(count, offset, expected, no_action):
    env, check, _, clock = scene(count, offset)
    start = env.current_step
    owner = runner(env)
    policy = owner.policy = Mock(server_episode_done=True, policy_dispatch_count=7)
    policy.server_episode_termination = {"status": "planning_exhausted"} if no_action else None
    policy.act.return_value = None if no_action else {}
    policy.need_infer.return_value = policy.inference_due.return_value = True
    if not no_action:
        env.current_step -= 1
    steps = []

    def step(action, final_action=False):
        if not final_action:
            assert action == {} and not env.need_infer and not env.settle_due
            clock.current_time += 1 / 30
            steps.append(env.current_step)
        return Pi.step(env, action, final_action=final_action)

    env.step = step
    evaluation = Mock(result={})
    owner.evaluate_episode({}, evaluation)
    assert len(steps) == expected
    assert check.is_finished() and check.progress_info["SCORE"] == 1
    assert env.execute_action.progress_info["POLICY_BUDGET"]["count"] == 7
    assert evaluation.episode_finished
    if expected:
        assert policy.act.call_count == 1
        termination = evaluation.terminal_result["termination"]
        assert (termination["native_step"], termination["validation_end_step"]) == (start, start + expected)


@pytest.mark.parametrize("case,steps", [("lost", 30), ("paused", 300), ("budget", 30), ("outside", 0), ("bearing", 0)])
def test_terminal_window_does_not_create_a_new_attempt(case, steps):
    env, check, guard, clock = scene()
    if case == "outside":
        env.pos = env.pos + [1, 0, 0]
    if case == "budget":
        guard.max_step = env.current_step + 30
    if case == "bearing":
        env.init_task_config["sub_task_name"] = "install_bearing_shaft_seat5mm"
    env.finish_on_current_frame()
    start = env.current_step

    def step(action):
        if case == "lost":
            env.pos = env.pos + [1, 0, 0]
        if case != "paused":
            clock.current_time += 1 / 30
        return Pi.step(env, action)

    env.step = step
    runner(env)._run_terminal_validation()
    assert env.current_step - start == steps
    assert not check.is_finished()


def test_parallel_windows_use_maximum_and_cannot_restart():
    env, long, _, clock = scene()
    other = parse_action(
        {"PlaceOnRivet": "other|keyboard_000|0,0,0|1,0,0,0|0.02|0.01|0.15|0.02|4"},
        env.task.task_progress,
        env,
    )
    read = env.api_core.get_obj_world_pose
    env.api_core.get_obj_world_pose = lambda path: (
        (np.zeros(3), np.array([1, 0, 0, 0])) if path.endswith("/other") else read(path)
    )
    other.start()
    env.finish_on_current_frame()
    window = env.terminal_validation
    assert window.end - window.start == 300  # 10 and 3 remaining, not 13
    while window.pending(env):
        clock.current_time += 1 / 30
        Pi.step(env, {})
        if env.current_step % 30 == 0 and other.is_running():
            if env.current_step == window.start + 30:
                other.target_rel_pos[0] = 1
            other.update(1.0)
            other.target_rel_pos[0] = 0
    assert other.is_canceled() and long.is_finished()


def test_hang_still_requires_its_exhausted_stage():
    env, _, _, _ = scene()
    env.init_task_config["sub_task_name"] = "hang_cups_on_cup_tree"
    env.api_core.get_obj_world_pose_matrix = lambda path: np.eye(4)
    hang = parse_action({"Hang": "cup|-1|5"}, env.task.task_progress, env)
    hang.start()
    termination = {"stage_budget": [{"stage": 2, "reason": "stage_budget_exhausted"}]}
    assert not TerminalValidation(env).pending(env)
    assert not TerminalValidation(env, termination).pending(env)
    budget = env.execute_action.progress_info["POLICY_BUDGET"]
    budget["count"] = budget["baseline"]
    window = TerminalValidation(env, termination)
    assert window.pending(env) and window.end - window.start == 120


def test_vector_validation_masks_only_ended_policies():
    left, right = scene(14), scene(9)
    envs = [left[0], right[0]]
    envs[0].current_step -= 1
    envs[1].current_step -= 1
    vec = Vec()
    vec.n_envs = vec._n_envs = 2
    vec._envs = envs
    vec._api_core = NS(read_terminal_frame=lambda f: f(), run_on_physics_loop=lambda f: f())
    vec._read_obs_direct = lambda e, idx: {}
    vec._maybe_render_on_demand = lambda actions: None
    vec.reset_all = lambda: [{}, {}]
    vec.set_depth_status = vec.set_infer_status = vec.do_eval_actions = Mock()
    policies = [
        Mock(server_episode_done=True, server_episode_termination=None, policy_dispatch_count=1),
        Mock(server_episode_done=False, server_episode_termination=None, policy_dispatch_count=2),
    ]
    wrapper = Mock()
    wrapper.get_policy = policies.__getitem__
    wrapper.need_infer_list.return_value = [True, True]
    masks = []

    def act(*args, active_mask, **kwargs):
        masks.append(tuple(active_mask))
        if len(masks) == 2:
            policies[1].server_episode_termination = {"status": "planning_exhausted"}
        assert len(masks) <= 182
        return [{} if enabled else None for enabled in active_mask]

    def step(actions, final_actions):
        for i, state in enumerate((left, right)):
            if actions[i] is not None:
                state[3].current_time += 1 / 30
        return vec._batch_read_obs_and_eval(actions, final_actions)

    vec.step = step
    wrapper.act_batch = act
    results = [Mock(result={}), Mock(result={})]
    runner(envs[0])._run_sync_episode(vec, wrapper, results)
    assert masks[:2] == [(True, True), (False, True)]
    assert all(mask == (False, False) for mask in masks[2:])
    assert left[1].is_finished() and right[1].is_finished()
    for result, wait in zip(results, (30, 180)):
        term = result.terminal_result["termination"]
        assert term["validation_end_step"] - term["native_step"] == wait
