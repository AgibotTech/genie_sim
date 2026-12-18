# Copyright (c) 2023-2026, AgiBot Inc. All Rights Reserved.
# Author: Genie Sim Team
# License: Mozilla Public License Version 2.0

from types import SimpleNamespace

import numpy as np
import pytest
from pxr import Gf, Sdf, Usd, UsdGeom

from geniesim_benchmark.benchmark.camera_lens import prepare_wrist_camera
from geniesim_benchmark.camera_calibration import camera_calibration


@pytest.mark.parametrize("name", ["Left_Camera", "Right_Camera"])
def test_wrist_rays_cover_sensor_without_changing_calibration(name):
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/base")
    path = "/base/" + name
    prim = UsdGeom.Camera.Define(stage, path).GetPrim()
    prefix = "omni:lensdistortion:opencvFisheye:"
    prim.CreateAttribute(prefix + "imageSize", Sdf.ValueTypeNames.Int2).Set(Gf.Vec2i(1920, 1536))
    lens = dict(
        fx=726.2366,
        fy=726.33655,
        cx=965.7987,
        cy=745.5315,
        k1=-0.0024797623,
        k2=-6.388e-7,
        k3=-0.0013551259,
        k4=0.000239,
    )
    for key, value in lens.items():
        prim.CreateAttribute(prefix + key, Sdf.ValueTypeNames.Float).Set(value)
    model = prim.CreateAttribute("omni:lensdistortion:model", Sdf.ValueTypeNames.Token)
    model.Set("opencvFisheye")
    # Standalone USD does not register Kit lens schemas.
    camera = SimpleNamespace(
        GetName=prim.GetName,
        GetAttribute=prim.GetAttribute,
        CreateAttribute=prim.CreateAttribute,
        GetAppliedSchemas=lambda: ["OmniLensDistortionOpenCvFisheyeAPI"],
        ApplyAPI=lambda schema: True,
        SetCustomDataByKey=prim.SetCustomDataByKey,
    )
    prepare_wrist_camera(camera, "G2_crsB_wuji")
    prepare_wrist_camera(camera, "G2_crsB_wuji")
    assert model.Get() == "ftheta"
    assert tuple(prim.GetAttribute(prefix + "imageSize").Get()) == (1920, 1536)

    def ftheta(key):
        return prim.GetAttribute("omni:lensdistortion:ftheta:" + key).Get()

    # Trace the full frame, including corners beyond 90 degrees, back through
    # the original OpenCV projection. A cropped or re-tuned lens must fail.
    x, y = np.meshgrid(np.linspace(0, 1919, 101), np.linspace(0, 1535, 81))
    cx, cy = ftheta("opticalCenter")
    dx, dy = x - cx, y - cy
    r = np.hypot(dx, dy)
    theta = np.polynomial.polynomial.polyval(r, [ftheta(f"k{i}") for i in range(5)])
    assert np.pi / 2 < theta.max() < np.radians(ftheta("maxFov") / 2)
    rd = theta + sum(lens[f"k{i}"] * theta ** (2 * i + 1) for i in range(1, 5))
    u = lens["cx"] + lens["fx"] * dx / r * rd
    v = lens["cy"] + lens["fy"] * dy / r * rd
    assert np.hypot(u - x, v - y).max() < 0.25

    params = dict(renderProductResolution=[1920, 1536], cameraViewTransform=np.eye(4), metersPerSceneUnit=1)
    depth = np.empty((1536, 1920), dtype=np.float32)
    rgb = np.empty((1536, 1920, 3), dtype=np.uint8)
    cal = camera_calibration(stage, path, "/base", params, rgb, depth, "frame")
    assert cal["available"] and cal["model"] == "opencv_fisheye", cal
    for key in ("fx", "fy", "cx", "cy"):
        assert cal[key] == pytest.approx(lens[key])
    assert cal["distortion"] == pytest.approx([lens[f"k{i}"] for i in range(1, 5)])
    params["renderProductResolution"] = [2560, 1536]
    assert not camera_calibration(stage, path, "/base", params, rgb, depth, "frame")["available"]


@pytest.mark.parametrize(
    "robot,name,schemas",
    [
        ("G1", "Left_Camera", ["OmniLensDistortionOpenCvFisheyeAPI"]),
        ("G2_crsB_wuji", "Head_Front_Camera", ["OmniLensDistortionOpenCvFisheyeAPI"]),
        ("G2_crsB_wuji", "Right_Camera", ["OmniLensDistortionOpenCvPinholeAPI"]),
    ],
)
def test_other_cameras_untouched(robot, name, schemas):
    camera = SimpleNamespace(GetName=lambda: name, GetAppliedSchemas=lambda: schemas)
    prepare_wrist_camera(camera, robot)
