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


def test_accepts_two_identical():
    assert h3._accepts([1.0, 1.0]) is True


def test_accepts_first_polluted_last_two_identical():
    # 实证形态：第一次被污染，后两次彼此一致 ⇒ 应采信（旧规则 kls[-1]==kls[0] 会误停）
    assert h3._accepts([1.775465789e-03, 1.779995742e-03, 1.779995742e-03]) is True
    assert h3._accepts([9.734685421e-01, 1.023720950e-02, 1.023720950e-02]) is True


def test_accepts_rejects_all_distinct():
    assert h3._accepts([1.0, 2.0, 3.0]) is False


def test_accepts_rejects_single_and_empty():
    assert h3._accepts([1.0]) is False
    assert h3._accepts([]) is False


def test_accepts_rejects_last_two_differ_without_duplicate():
    assert h3._accepts([1.0, 2.0]) is False
    # [1.0, 2.0, 1.0] 首尾相同 ⇒ 多数表决采信 1.0（见上一条测试）


def test_accepts_middle_polluted_first_and_third_identical():
    # 实证形态（H2 layerkl 2026-12-26 19:44）：中间一次被污染，首尾一致
    # ⇒ 应采信首尾共同值（「后两次连续一致」规则仍会误停）
    assert h3._accepts([7.430529222e-04, 6.376876263e-04, 7.430529222e-04]) is True
    assert h3._accepted_value(
        [7.430529222e-04, 6.376876263e-04, 7.430529222e-04]) == 7.430529222e-04


def test_accepts_first_two_identical():
    assert h3._accepts([1.0, 1.0, 2.0]) is True
    assert h3._accepted_value([1.0, 1.0, 2.0]) == 1.0
