# SPDX-License-Identifier: MIT
"""scripts/run_h3_phi.py 纯逻辑测试（零 torch、零权重、零 GPU）。"""
import importlib.util
import os

spec = importlib.util.spec_from_file_location(
    "run_h3_phi", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "scripts", "run_h3_phi.py"))
h3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(h3)


def test_phi_for_keep():
    assert h3.phi_for_keep(8, 64) == 0.125
    assert h3.phi_for_keep(24, 64) == 0.375
    assert h3.phi_for_keep(32, 64) == 0.5


def test_adjudicate_phi_heat_lower():
    per = {"u": [0.003] * 16, "heat": [0.002] * 16, "idx": [0.004] * 16}
    adj = h3.adjudicate_phi(per, keep=8, E=64)
    assert adj["direction_u_vs_heat"] == "heat_lower"
    assert adj["pairwise_strictly_lower"]["u_vs_heat"] == 0
    assert adj["pairwise_strictly_lower"]["heat_vs_u"] == 16
    assert abs(adj["rel_lower_heat_vs_u"] - 1.0 / 3.0) < 1e-12
    assert adj["phi"] == 0.125


def test_adjudicate_phi_u_lower():
    per = {"u": [0.001] * 16, "heat": [0.002] * 16, "idx": [0.003] * 16}
    adj = h3.adjudicate_phi(per, keep=32, E=64)
    assert adj["direction_u_vs_heat"] == "u_lower"
    assert adj["pairwise_strictly_lower"]["u_vs_heat"] == 16


def test_adjudicate_phi_indistinguishable():
    per = {"u": [0.002] * 16, "heat": [0.002 - 5e-10] * 16, "idx": [0.003] * 16}
    adj = h3.adjudicate_phi(per, keep=24, E=64)
    assert adj["direction_u_vs_heat"] == "indistinguishable"


def test_adjudicate_phi_rejects_missing_strategy():
    try:
        h3.adjudicate_phi({"u": [0.001], "heat": [0.002]}, keep=8, E=64)
    except ValueError:
        return
    raise AssertionError("缺策略时未抛错")
