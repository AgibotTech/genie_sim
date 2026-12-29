# Copyright (c) 2023-2026, AgiBot Inc. All Rights Reserved.
# Author: Genie Sim Team
# License: Mozilla Public License Version 2.0

"""Forward teleop keys from the Isaac Sim window to the keyboard teleop device.

Enabled by ``teleop.keyboard.source: isaac`` in the task YAML. Keys are read
from the Isaac Sim application window only (not the whole desktop), consumed
before Kit hotkeys (Space play/pause, F frame, H hide, ...) and sent as a
snapshot of the held keys over local UDP to ``geniesim_teleop``'s
``KeyboardDevice(source="isaac")``.

Datagram: JSON ``{"seq": int, "keys": [names], "active": bool}``. Key names
match the pynput names the device already uses (``w``, ``space``,
``shift_l``, ``shift_r``). A snapshot is sent on every change and as a
heartbeat at ~20 Hz; the device releases everything when heartbeats stop.

F2 toggles capture so the Isaac UI can be used normally.

Keys only reach Isaac while its window has keyboard focus; the status window
says so while it does not. Some X11 setups report a held key as repeated
release/press pairs instead of KEY_REPEAT events. A release therefore only
takes effect once no press of the same key follows within RELEASE_GRACE_S
(and at least two app updates), so held keys stay held and toggle keys such
as G do not re-fire.
"""

import json
import socket
import time

import carb
import carb.input
import omni.appwindow
import omni.kit.app

DEFAULT_PORT = 8098
HEARTBEAT_S = 0.05
TOGGLE_KEY = "F2"
# Autorepeat release/press pairs arrive together; a real release outlasts this.
RELEASE_GRACE_S = 0.08
RELEASE_GRACE_UPDATES = 2

# carb KeyboardInput name -> device key name. Only these are captured.
_LETTERS = "WASDQERFUJIKOPGHBC"
KEY_NAMES = {c: c.lower() for c in _LETTERS}
KEY_NAMES.update({"SPACE": "space", "LEFT_SHIFT": "shift_l", "RIGHT_SHIFT": "shift_r"})

KEY_MAP_TEXT = (
    "Drive:  W/S forward/back   A/D strafe   Q/E turn\n"
    "Arms:   hold L-Shift (left) or R-Shift (right) +\n"
    "        W/S up/down  A/D x  R/F y   U/J I/K O/P rotate\n"
    "Grippers: G left  H right    Space: reset pose\n"
    "B: record    C: playback    F2: pause/resume keys"
)


class KeyboardForwarder:
    def __init__(self, port=DEFAULT_PORT, host="127.0.0.1", show_window=True):
        self._addr = (host, int(port))
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setblocking(False)
        self._pressed = set()
        # key -> (monotonic time, update count) of a release not yet applied
        self._pending_release = {}
        self._updates = 0
        self._focused = None
        self._active = True
        self._seq = 0
        self._last_send = 0.0
        self._status_label = None
        self._keys_label = None
        self._window = None

        self._input = carb.input.acquire_input_interface()
        self._app_window = omni.appwindow.get_default_app_window()
        keyboard = self._app_window.get_keyboard()
        # order=0: run before Kit's hotkey handlers so captured keys can be consumed.
        self._input_sub = self._input.subscribe_to_input_events(
            self._on_input, carb.input.EVENT_TYPE_ALL, keyboard, 0
        )
        self._update_sub = (
            omni.kit.app.get_app()
            .get_update_event_stream()
            .create_subscription_to_pop(self._on_update, name="geniesim_keyboard_forward")
        )
        if show_window:
            try:
                self._build_window()
            except Exception as exc:  # UI is optional; forwarding still works.
                carb.log_warn(f"[KeyboardForwarder] no status window: {exc}")
        carb.log_info(f"[KeyboardForwarder] forwarding Isaac window keys to udp://{host}:{port}")
        print(f"[KeyboardForwarder] Keyboard teleop reads keys from the Isaac Sim window (udp {host}:{port})")

    # -- input -------------------------------------------------------------

    def _on_input(self, event):
        """Return False to consume the event, True to let Kit handle it."""
        kb_event = event.event
        etype = kb_event.type
        if etype not in (
            carb.input.KeyboardEventType.KEY_PRESS,
            carb.input.KeyboardEventType.KEY_REPEAT,
            carb.input.KeyboardEventType.KEY_RELEASE,
        ):
            return True
        name = kb_event.input.name
        if name == TOGGLE_KEY:
            if etype == carb.input.KeyboardEventType.KEY_PRESS:
                self._active = not self._active
                self._pressed.clear()
                self._pending_release.clear()
                self._send(force=True)
                self._refresh_window()
            return False
        key = KEY_NAMES.get(name)
        if key is None or not self._active:
            return True
        if etype == carb.input.KeyboardEventType.KEY_PRESS:
            if self._pending_release.pop(key, None) is not None:
                return False  # autorepeat release/press pair: the key is still held
            if key not in self._pressed:
                self._pressed.add(key)
                self._send(force=True)
        elif etype == carb.input.KeyboardEventType.KEY_RELEASE:
            if key in self._pressed:
                self._pending_release[key] = (time.monotonic(), self._updates)
        return False

    def _on_update(self, _event):
        self._updates += 1
        focused = bool(self._app_window.is_focused())
        if focused != self._focused:
            self._focused = focused
            self._refresh_window()
        # Release everything when the window loses focus (no release events arrive then).
        if not focused and (self._pressed or self._pending_release):
            self._pressed.clear()
            self._pending_release.clear()
            self._send(force=True)
        self._apply_releases()
        self._send(force=False)

    def _apply_releases(self):
        now = time.monotonic()
        expired = [
            key
            for key, (stamp, update) in self._pending_release.items()
            if now - stamp >= RELEASE_GRACE_S and self._updates - update >= RELEASE_GRACE_UPDATES
        ]
        for key in expired:
            del self._pending_release[key]
            self._pressed.discard(key)
        if expired:
            self._send(force=True)

    # -- output ------------------------------------------------------------

    def _send(self, force):
        now = time.monotonic()
        if not force and now - self._last_send < HEARTBEAT_S:
            return
        self._last_send = now
        self._seq += 1
        payload = {"seq": self._seq, "keys": sorted(self._pressed), "active": self._active}
        try:
            self._sock.sendto(json.dumps(payload).encode(), self._addr)
        except OSError:
            pass  # teleop not listening yet; heartbeats continue
        if force:
            self._refresh_window()

    # -- status window -----------------------------------------------------

    def _build_window(self):
        import omni.ui as ui

        self._window = ui.Window("Keyboard teleop", width=430, height=210)
        with self._window.frame:
            with ui.VStack(spacing=6):
                self._status_label = ui.Label("", height=20)
                self._keys_label = ui.Label("", height=20)
                ui.Label(KEY_MAP_TEXT, word_wrap=True)
        self._refresh_window()

    def _refresh_window(self):
        if self._status_label is None:
            return
        if not self._active:
            self._status_label.text = "Keys: PAUSED - Isaac shortcuts work normally (F2 to resume)"
        elif self._focused is False:
            self._status_label.text = "Keys: click this Isaac Sim window to drive (it has no keyboard focus)"
        else:
            self._status_label.text = "Keys: captured while this Isaac window is focused (F2 to pause)"
        self._keys_label.text = "Held: " + (", ".join(sorted(self._pressed)) or "-")

    def shutdown(self):
        self._pressed.clear()
        self._pending_release.clear()
        try:
            self._send(force=True)
        except Exception:
            pass
        self._input.unsubscribe_to_input_events(self._input_sub)
        self._update_sub = None
        if self._window is not None:
            self._window.destroy()
            self._window = None
        self._sock.close()
