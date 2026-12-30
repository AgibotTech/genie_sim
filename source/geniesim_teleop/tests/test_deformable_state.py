# SPDX-License-Identifier: MPL-2.0

"""Static deformable mapping validation without a simulator or ROS runtime."""

from types import SimpleNamespace

import numpy as np
import pytest

from geniesim_teleop.data_recording.deformable_state import MAPPING_DTYPE, DeformableStateDecoder


def decode(indices, instance_count):
    rows = np.zeros(len(indices), dtype=MAPPING_DTYPE)
    rows["binding_index"] = indices
    mapping = SimpleNamespace(
        is_bigendian=False, height=1, width=len(rows), point_step=rows.itemsize, data=rows.tobytes()
    )
    info = {
        "schema_version": 2,
        "points_coordinate_space": "world",
        "mapping_point_count": len(rows),
        "instances": [
            {
                "binding_index": i,
                "mesh_prim_path": f"/World/Mesh{i}",
                "parent_prim_path": "/World",
                "vertex_count": 1,
                "mapping_kind": "particle_direct_v1",
            }
            for i in range(instance_count)
        ],
    }
    return DeformableStateDecoder(info, mapping)


@pytest.mark.parametrize("indices,count", [([0, 1], 1), ([0], 0)])
def test_unknown_binding_is_not_dropped(indices, count):
    with pytest.raises(ValueError, match="binding"):
        decode(indices, count)


def test_mapping_rows_need_not_be_in_binding_order():
    decoder = decode([1, 0], 2)
    assert [item["binding_index"] for item in decoder.instances] == [0, 1]
