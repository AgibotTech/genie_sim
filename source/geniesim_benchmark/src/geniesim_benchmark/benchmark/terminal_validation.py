# Copyright (c) 2023-2026, AgiBot Inc. All Rights Reserved.
# License: Mozilla Public License, Version 2.0
"""Bound the physical checks remaining after the policy's last frame."""


def _hang_budget_exhausted(running, termination):
    exhausted = {
        row["stage"]
        for row in (termination or {}).get("stage_budget") or ()
        if isinstance(row, dict) and row.get("reason") == "stage_budget_exhausted" and type(row.get("stage")) is int
    }
    for row in running:
        if row["class_name"] == "PolicyDispatchBudget":
            budget = row["acion_obj"].progress_info["POLICY_BUDGET"]
            if budget["step"] in exhausted and budget["count"] >= budget["baseline"]:
                return True
    return False


class TerminalValidation:
    """Snapshot eligible windows once. Each gets its own deadline on the native check grid."""

    def __init__(self, env, termination=None):
        self.start = env.current_step
        running = [row for row in env.task.task_progress if row["acion_obj"].is_running()]
        keycap = env.init_task_config.get("sub_task_name", "").startswith("keyboard_keycap_swap_")
        # Hang has its own no-action exhaustion contract. Other tasks sharing
        # PlaceOnRivet (e.g. bearing assembly) retain their normal end frame.
        allow_hang = termination is not None and _hang_budget_exhausted(running, termination)
        self.deadlines = {}
        for row in running:
            name = row["class_name"]
            if (keycap and name == "PlaceOnRivet") or (allow_hang and name == "Hang"):
                action = row["acion_obj"]
                checks = action.remaining_stability_checks
                self.deadlines[action] = (self.start // 30 + checks) * 30
        # Concurrent checks run together, never serially. Do not sample past
        # the stage limit even if StepOut would only fire at the next poll.
        self.end = max([self.start, *self.deadlines.values()])
        for row in running:
            if row["class_name"] == "StepOut":
                guard = row["acion_obj"]
                self.end = min(self.end, guard.ref_step + guard.max_step)

    def pending(self, env):
        if env.has_done or env.current_step >= self.end:
            return False
        expired = [
            action
            for action, deadline in self.deadlines.items()
            if env.current_step >= deadline or not action.remaining_stability_checks
        ]
        if len(expired) == len(self.deadlines):
            return False
        for action in expired:
            # A longer sibling must not let a lost or unopened window restart.
            del self.deadlines[action]
            if action.is_running():
                action.stop()
        return True

    def record(self, env, evaluation):
        if env.current_step > self.start:
            evaluation.result["termination"] = {
                "source": "policy",
                "native_step": self.start,
                "validation_end_step": env.current_step,
            }
