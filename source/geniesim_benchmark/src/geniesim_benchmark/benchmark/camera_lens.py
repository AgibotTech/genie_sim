# Copyright (c) 2023-2026, AgiBot Inc. All Rights Reserved.
# Author: Genie Sim Team
# License: Mozilla Public License Version 2.0

"""Preserve the calibrated Wuji wrist field of view on Isaac Sim 6.2."""

import numpy as np
from pxr import Gf, Sdf

_SOURCE_MODEL = "geniesim:sourceLensModel"


def calibration_model(prim):
    """Use the original calibration only for lenses converted here."""
    model = prim.GetAttribute("omni:lensdistortion:model").Get()
    if model == "ftheta":
        return prim.GetCustomDataByKey(_SOURCE_MODEL) or model
    return model


def prepare_wrist_camera(prim, robot_name):
    """Render the asset's OpenCV projection through RTX's explicit-FOV lens.

    Since the 5.1 -> 6.2 migration, RTX clips opencvFisheye rays outside
    half the sensor width. F-theta accepts a diagonal FOV, including rays
    behind the optical plane. Both lenses use the original sensor raster.
    """
    if robot_name != "G2_crsB_wuji" or not prim or prim.GetName() not in ("Left_Camera", "Right_Camera"):
        return
    if "OmniLensDistortionOpenCvFisheyeAPI" not in prim.GetAppliedSchemas():
        return
    model = prim.GetAttribute("omni:lensdistortion:model")
    if model.Get() != "opencvFisheye":
        return

    def read(key):
        return prim.GetAttribute("omni:lensdistortion:opencvFisheye:" + key).Get()

    width, height = read("imageSize")
    cx, cy = read("cx"), read("cy")
    # Wuji's two focal lengths differ by 0.1 px. F-theta is radially symmetric.
    focal = (read("fx") + read("fy")) / 2
    k1, k2, k3, k4 = (read(key) for key in ("k1", "k2", "k3", "k4"))
    corner = np.hypot(max(cx, width - cx), max(cy, height - cy))

    # Invert OpenCV's radius(theta) over the entire sensor. Weight the ends
    # of the fit to bound error at the corners and force theta(0) = 0.
    def radius(theta):
        t = theta**2
        return focal * theta * (1 + t * (k1 + t * (k2 + t * (k3 + t * k4))))

    angles = np.linspace(0, np.pi, 2049)
    limit = np.interp(corner, radius(angles), angles)
    theta = limit * (1 - np.cos(np.linspace(0, np.pi, 128))) / 2
    coeffs = np.polynomial.polynomial.polyfit(radius(theta), theta, deg=[1, 2, 3, 4])

    prim.ApplyAPI("OmniLensDistortionFthetaAPI")
    prim.SetCustomDataByKey(_SOURCE_MODEL, "opencvFisheye")
    prefix = "omni:lensdistortion:ftheta:"
    prim.CreateAttribute(prefix + "opticalCenter", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(cx, cy))
    fields = dict(nominalWidth=width, nominalHeight=height, maxFov=np.ceil(2 * np.degrees(limit)) + 1)
    fields.update({f"k{i}": value for i, value in enumerate(coeffs)})
    for key, value in fields.items():
        prim.CreateAttribute(prefix + key, Sdf.ValueTypeNames.Float).Set(float(value))
    model.Set("ftheta")
