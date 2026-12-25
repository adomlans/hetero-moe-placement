# SPDX-License-Identifier: MIT
"""scripts/probe_h4_transfer.py 纯逻辑测试（零 torch、零权重、零 GPU）。"""
import importlib.util
import math
import os

spec = importlib.util.spec_from_file_location(
    "probe_h4_transfer", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                       "..", "scripts", "probe_h4_transfer.py"))
h4 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(h4)


def test_tensor_bytes_and_expert_bytes():
    assert h4.tensor_bytes((64, 1024, 2048), 2) == 64 * 1024 * 2048 * 2
    roles = {"gate_up_proj": ((2, 3), 2), "down_proj": ((3, 4), 2)}
    assert h4.expert_bytes(roles) == (6 + 12) * 2


def test_resident_and_worst_case():
    assert h4.resident_bytes(16, 16, 1000) == 256000
    assert h4.worst_case_bytes_per_token(16, 8, 1000) == 128000


def test_time_lower_bound():
    assert h4.time_lower_bound_seconds(1e9, 10.0) == 0.1
    assert math.isnan(h4.time_lower_bound_seconds(1e9, 0.0))


def test_feasibility():
    feas = h4.feasibility(total_bytes=20, gpu_free_bytes=15,
                          resident_by_keep={16: 10, 32: 20})
    assert feas["full_model_fits_gpu"] is False
    assert feas["resident_set_fits_gpu"] == {"16": True, "32": False}
