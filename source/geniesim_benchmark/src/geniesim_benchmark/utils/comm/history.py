# Copyright (c) 2026, AgiBot Inc. All Rights Reserved.
# Author: Genie Sim Team
# License: Mozilla Public License Version 2.0

"""CoRobot history settings and sampling for a single action chunk."""

from io import BytesIO
from typing import NamedTuple

from PIL import Image


class HistoryConfig(NamedTuple):
    interval: int
    last_n: int
    resolution: dict[str, tuple[int, int]]

    def sample_steps(self, count: int) -> range:
        """Completed actions before the next observation, excluding that observation."""
        if not self.interval:
            return range(0)
        steps = range(self.interval, count, self.interval)
        return steps[-self.last_n:] if self.last_n else steps

    def size(self, camera, width, height):
        default = (width, height) if camera == "head" else (max(1, width // 2), max(1, height // 2))
        w, h = self.resolution.get(camera, default)
        return min(w, width), min(h, height)


def parse_history_config(result) -> HistoryConfig:
    """Use the nested per-reply settings, falling back to the interval-only field."""

    def nonnegative(value):
        try:
            return max(int(value or 0), 0)
        except (TypeError, ValueError, OverflowError):
            return 0

    cfg = result.get("history")
    if not isinstance(cfg, dict):
        cfg = {}
    interval = nonnegative(cfg.get("interval")) or nonnegative(result.get("hist_frame_interval"))
    resolution = {}
    sizes = cfg.get("resolution")
    if isinstance(sizes, dict):
        for camera in ("head", "hand_left", "hand_right"):
            size = sizes.get(camera)
            if isinstance(size, (list, tuple)) and len(size) >= 2:
                width, height = nonnegative(size[0]), nonnegative(size[1])
                if width and height:
                    resolution[camera] = (width, height)
    return HistoryConfig(interval, nonnegative(cfg.get("last_n")), resolution)


def encode_jpeg(image):
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=95)
    return {"encoding": "JPEG", "image_data": buffer.getvalue(), "height": image.height, "width": image.width}


def history_frame(images, config: HistoryConfig):
    """Encode a synchronized RGB triplet. IPC already supplies wire JPEG records."""
    frame = {}
    for name, alias in (("head", "head"), ("hand_left", "left_hand"), ("hand_right", "right_hand")):
        image = images.get(alias)
        if image is None:
            image = images[name]
        if isinstance(image, dict):
            size = config.size(name, image["width"], image["height"])
            if size == (image["width"], image["height"]):
                frame[name] = image
                continue
            with Image.open(BytesIO(image["image_data"])) as source:
                frame[name] = encode_jpeg(source.resize(size, Image.BOX))
        else:
            source = Image.fromarray(image)
            size = config.size(name, *source.size)
            if size != source.size:
                source = source.resize(size, Image.BOX)
            frame[name] = encode_jpeg(source)
    return frame
