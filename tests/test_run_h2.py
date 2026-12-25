# SPDX-License-Identifier: MIT
"""scripts/run_h2.py 纯逻辑测试（零 torch、零权重、零 GPU）。"""
import importlib.util
import os

spec = importlib.util.spec_from_file_location(
    "run_h2", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "..", "scripts", "run_h2.py"))
h2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(h2)


def test_adjudicate_h2_heat_lower_consistent():
    per = {"u": [0.003] * 16, "heat": [0.002] * 16, "idx": [0.004] * 16}
    adj = h2.adjudicate_h2(per)
    assert adj["direction_u_vs_heat"] == "heat_lower"
    assert adj["direction_consistent_with_seg0"] is True
    assert adj["pairwise_strictly_lower"]["heat_vs_u"] == 16
    assert adj["keep"] == 16 and adj["phi"] == 0.25


def test_adjudicate_h2_u_lower_inconsistent():
    per = {"u": [0.001] * 16, "heat": [0.002] * 16, "idx": [0.003] * 16}
    adj = h2.adjudicate_h2(per)
    assert adj["direction_u_vs_heat"] == "u_lower"
    assert adj["direction_consistent_with_seg0"] is False
    assert "不一致" in adj["verdict"]


def test_adjudicate_h2_indistinguishable():
    per = {"u": [0.002] * 16, "heat": [0.002 - 5e-10] * 16, "idx": [0.003] * 16}
    adj = h2.adjudicate_h2(per)
    assert adj["direction_u_vs_heat"] == "indistinguishable"
    assert adj["direction_consistent_with_seg0"] is False


def test_adjudicate_h2_rejects_missing_strategy():
    try:
        h2.adjudicate_h2({"u": [0.001], "heat": [0.002]})
    except ValueError:
        return
    raise AssertionError("缺策略时未抛错")
