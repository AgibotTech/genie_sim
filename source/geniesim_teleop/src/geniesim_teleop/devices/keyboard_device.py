#!/usr/bin/env python3
# Copyright (c) 2023-2026, AgiBot Inc. All Rights Reserved.
# Author: Genie Sim Team
# License: Mozilla Public License Version 2.0

"""Keyboard teleoperation device using pynput.

Maps keyboard keys to robot arm poses and chassis velocity commands,
producing the same output schema as ``PicoDevice`` so the existing
``TeleOp`` loop works unchanged.

Key layout
----------
No modifier                  -> chassis (base) motion
Left Shift held              -> left arm clutch (l_on)
Right Shift held             -> right arm clutch (r_on)

Chassis (no modifier held):
  W / S                      -> forward / backward  (l_axisY)
  A / D                      -> strafe left / right (l_axisX)
  Q / E                      -> yaw left / right    (r_axisX)

Arm (with respective Shift held):
  W / S                      -> arm +z / -z
  A / D                      -> arm -x / +x
  R / F                      -> arm +y / -y
  U / J                      -> arm +roll / -roll
  I / K                      -> arm +pitch / -pitch
  O / P                      -> arm +yaw / -yaw

Other:
  Space                      -> reset whole robot   (l_x)
  G / H                      -> toggle left / right gripper (l_eef / r_eef)
  B                          -> recording trigger   (extra_r / r_b)
  C                          -> playback trigger    (extra_l)
  Esc / Ctrl-C               -> stop (handled by TeleOp)

Output schema matches ``PicoDevice.output``:
  left / right  -> [x, y, z, qx, qy, qz, qw] accumulated absolute target pose
  l_on / r_on   -> clutch active booleans
  l_eef / r_eef -> gripper command (0.0 closed, 1.0 open)
  l_x           -> reset whole robot
  r_b           -> recording trigger
  extra_l       -> playback trigger
  l_axisX/Y, r_axisX/Y -> chassis velocity axes
"""

import json
import socket
import threading
import time
from copy import copy

import numpy as np

from geniesim_teleop.devices.teleop_device import TeleopDevice
from geniesim_teleop.utils.logger import logger


# Key source "isaac": snapshots from the Isaac Sim window (geniesim_benchmark
# app/keyboard_forward.py) over local UDP. Without a snapshot for this long,
# every key is treated as released.
ISAAC_DEFAULT_PORT = 8098
ISAAC_STALE_S = 0.5

# Increment per update cycle while a key is held (target 30 Hz)
POS_STEP = 0.005   # metres per cycle
ROT_STEP = 0.015   # radians per cycle (~0.86 deg)


def _quat_from_euler(axis, angle):
    """Return [x, y, z, w] quaternion for rotation about ``axis`` by ``angle`` rad."""
    half = angle / 2.0
    s = np.sin(half)
    c = np.cos(half)
    if axis == "x":
        return np.array([s, 0.0, 0.0, c])
    if axis == "y":
        return np.array([0.0, s, 0.0, c])
    if axis == "z":
        return np.array([0.0, 0.0, s, c])
    raise ValueError(f"unsupported axis {axis}")


def _quat_mul(q1, q2):
    """Hamilton product q1 * q2, both [x, y, z, w]."""
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return np.array([
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    ])


def _quat_norm(q):
    """Normalise a quaternion [x, y, z, w]."""
    n = float(np.linalg.norm(q))
    if n > 1e-9:
        return q / n
    return q


def _identity_pose():
    """Return [x, y, z, qx, qy, qz, qw] identity pose."""
    return [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]


class KeyboardDevice(TeleopDevice):
    """Keyboard-driven teleop device producing PicoDevice-compatible output."""

    def __init__(self, host_ip=None, port=8080, robot_cfg="G2_omnipicker",
                 input_timeout_s=0.25, pos_step=POS_STEP, rot_step=ROT_STEP,
                 source="pynput", isaac_port=ISAAC_DEFAULT_PORT):
        super().__init__()
        if source not in ("pynput", "isaac"):
            raise ValueError(f"Unsupported keyboard source {source!r}; use 'pynput' or 'isaac'")
        self.source = source
        self.isaac_port = int(isaac_port)
        self._isaac_sock = None
        self._isaac_thread = None
        self._isaac_last_rx = 0.0
        self._running = False
        self.host_ip = host_ip
        self.port = port
        self.robot_cfg = robot_cfg
        self.input_timeout_s = input_timeout_s
        self.pos_step = pos_step
        self.rot_step = rot_step

        # Key state (thread-safe)
        self._pressed = set()
        self._lock = threading.Lock()

        # Accumulated arm targets (absolute, start at identity)
        self._left_target = _identity_pose()
        self._right_target = _identity_pose()
        # Clutch anchors: None until the respective Shift is first pressed
        self._left_anchor = None
        self._right_anchor = None
        # Previous Shift state for rising-edge detection (re-anchor)
        self._left_shift_prev = False
        self._right_shift_prev = False

        # Gripper state: 0.0 = closed, 1.0 = open (omnipicker position mode)
        self._gripper_l = 0.0
        self._gripper_r = 0.0
        self._gripper_on_l = False
        self._gripper_on_r = False

        # Latched single-shot buttons (cleared after each update() read)
        self._reset_latched = False
        self._record_latched = False
        self._playback_latched = False

        self._listener = None

    # -- pynput callbacks --------------------------------------------------

    def _on_press(self, key):
        with self._lock:
            name = self._key_name(key)
            self._pressed.add(name)
            self._handle_edge(name)

    def _on_release(self, key):
        with self._lock:
            self._pressed.discard(self._key_name(key))

    @staticmethod
    def _key_name(key):
        from pynput import keyboard

        if isinstance(key, keyboard.Key):
            return key.name
        if isinstance(key, keyboard.KeyCode):
            return (key.char or str(key)).lower()
        return str(key).lower()

    def _handle_edge(self, name):
        """Edge-triggered actions for momentary buttons (called on key press)."""
        if name == "space":
            self._reset_latched = True
        elif name == "b":
            self._record_latched = True
        elif name == "c":
            self._playback_latched = True
        elif name == "g":
            self._gripper_on_l = not self._gripper_on_l
            self._gripper_l = 1.0 if self._gripper_on_l else 0.0
        elif name == "h":
            self._gripper_on_r = not self._gripper_on_r
            self._gripper_r = 1.0 if self._gripper_on_r else 0.0

    # -- TeleopDevice interface ------------------------------------------

    # -- Isaac Sim window source -----------------------------------------

    def _isaac_loop(self):
        while self._running:
            try:
                data, sender = self._isaac_sock.recvfrom(4096)
            except socket.timeout:
                continue
            except OSError:
                break
            try:
                message = json.loads(data.decode())
                keys = {str(k) for k in message["keys"]}
            except (ValueError, KeyError, TypeError):
                continue
            try:
                # Tell the Isaac forwarder teleop is live, so its panel can say "drive now".
                self._isaac_sock.sendto(json.dumps({"ack": message.get("seq")}).encode(), sender)
            except OSError:
                pass
            with self._lock:
                for name in keys - self._pressed:
                    self._handle_edge(name)
                self._pressed = keys
                self._isaac_last_rx = time.monotonic()

    def initialize(self):
        if self.source == "isaac":
            self._isaac_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self._isaac_sock.bind(("127.0.0.1", self.isaac_port))
            self._isaac_sock.settimeout(0.2)
            self._running = True
            self._isaac_thread = threading.Thread(target=self._isaac_loop, name="keyboard-isaac", daemon=True)
            self._isaac_thread.start()
            logger.info(
                f"[KeyboardDevice] reading keys from the Isaac Sim window (udp 127.0.0.1:{self.isaac_port}) — "
                "Shift+WASD/RF/UIJKOP = arms, WASD/QE = chassis, "
                "G/H = grippers, Space = reset, B = record, C = playback"
            )
            return
        from pynput import keyboard

        self._listener = keyboard.Listener(
            on_press=self._on_press,
            on_release=self._on_release,
        )
        self._listener.start()
        logger.info(
            "[KeyboardDevice] listener started — "
            "Shift+WASD/RF/UIJKOP = arms, WASD/QE = chassis, "
            "G/H = grippers, Space = reset, B = record, C = playback"
        )

    def update(self):
        with self._lock:
            if self.source == "isaac" and time.monotonic() - self._isaac_last_rx > ISAAC_STALE_S:
                # Isaac window gone or stalled: release everything.
                self._pressed = set()
            pressed = set(self._pressed)
            reset = self._reset_latched
            record = self._record_latched
            playback = self._playback_latched
            # Clear latches after reading (single-shot)
            self._reset_latched = False
            self._record_latched = False
            self._playback_latched = False
            gripper_l = self._gripper_l
            gripper_r = self._gripper_r
            left_shift = "shift_l" in pressed
            right_shift = "shift_r" in pressed

        # Rising-edge detection for clutch re-anchor (matches ControllerPoseClutch)
        left_rising = left_shift and not self._left_shift_prev
        right_rising = right_shift and not self._right_shift_prev
        self._left_shift_prev = left_shift
        self._right_shift_prev = right_shift

        output = {
            "left": None,
            "right": None,
            "l_on": False,
            "r_on": False,
            "l_eef": gripper_l,
            "r_eef": gripper_r,
            "l_x": bool(reset),
            "r_a": False,   # waist control not mapped to keyboard
            "r_b": bool(record),
            "extra_l": bool(playback),
            "l_axisX": 0.0,
            "l_axisY": 0.0,
            "r_axisX": 0.0,
            "r_axisY": 0.0,
        }

        # ---- Chassis control (no Shift held) ----
        if not left_shift and not right_shift:
            if "w" in pressed:
                output["l_axisY"] = 1.0
            if "s" in pressed:
                output["l_axisY"] = -1.0
            if "a" in pressed:
                output["l_axisX"] = -1.0
            if "d" in pressed:
                output["l_axisX"] = 1.0
            if "q" in pressed:
                output["r_axisX"] = -1.0
            if "e" in pressed:
                output["r_axisX"] = 1.0

        # ---- Left arm control (Left Shift clutch) ----
        if left_shift:
            self._apply_arm_delta("left", pressed, reanchor=left_rising)
            output["left"] = self._left_target
            output["l_on"] = True

        # ---- Right arm control (Right Shift clutch) ----
        if right_shift:
            self._apply_arm_delta("right", pressed, reanchor=right_rising)
            output["right"] = self._right_target
            output["r_on"] = True

        return output

    def _apply_arm_delta(self, arm, pressed, reanchor=False):
        """Accumulate position/rotation deltas into the arm target pose."""
        if arm == "left":
            target = self._left_target
            anchor_attr = "_left_anchor"
        else:
            target = self._right_target
            anchor_attr = "_right_anchor"

        anchor = getattr(self, anchor_attr)
        # Capture (or re-capture) anchor on clutch engagement
        if reanchor or anchor is None:
            anchor = list(target)
            setattr(self, anchor_attr, anchor)

        dx = dy = dz = 0.0
        drot = [0.0, 0.0, 0.0, 1.0]  # xyzw quaternion (identity)

        if "w" in pressed:
            dz += self.pos_step
        if "s" in pressed:
            dz -= self.pos_step
        if "a" in pressed:
            dx -= self.pos_step
        if "d" in pressed:
            dx += self.pos_step
        if "r" in pressed:
            dy += self.pos_step
        if "f" in pressed:
            dy -= self.pos_step

        # Rotation deltas (compose small quaternion onto current target)
        if "u" in pressed:
            drot = _quat_from_euler("x", self.rot_step)
        elif "j" in pressed:
            drot = _quat_from_euler("x", -self.rot_step)
        elif "i" in pressed:
            drot = _quat_from_euler("y", self.rot_step)
        elif "k" in pressed:
            drot = _quat_from_euler("y", -self.rot_step)
        elif "o" in pressed:
            drot = _quat_from_euler("z", self.rot_step)
        elif "p" in pressed:
            drot = _quat_from_euler("z", -self.rot_step)
        else:
            drot = None

        # Apply position deltas
        target[0] += dx
        target[1] += dy
        target[2] += dz

        # Apply rotation delta (if any rotation key pressed)
        if drot is not None:
            current_rot = np.array(target[3:], dtype=float)
            new_rot = _quat_mul(current_rot, drot)
            target[3:] = _quat_norm(new_rot)

    def extra_l(self):
        """Playback trigger (left-controller 'against' button equivalent)."""
        with self._lock:
            return self._playback_latched

    def extra_r(self):
        """Recording trigger (right-controller 'resetbh' button equivalent)."""
        with self._lock:
            return self._record_latched

    def close(self):
        self._running = False
        if self._isaac_sock is not None:
            self._isaac_sock.close()
            self._isaac_sock = None
        if self._isaac_thread is not None:
            self._isaac_thread.join(timeout=1.0)
            self._isaac_thread = None
        if self._listener is not None:
            self._listener.stop()
            self._listener = None
        logger.info("[KeyboardDevice] listener stopped")