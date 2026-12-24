# SPDX-License-Identifier: MIT
"""scripts/run_protocol.py 纯逻辑测试（零 torch、零权重、零 GPU）。"""
import importlib.util
import os

spec = importlib.util.spec_from_file_location(
    "run_protocol", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                  "..", "scripts", "run_protocol.py"))
rp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rp)


def test_order_for_u_heat_idx_and_ties():
    assert rp.order_for("u", [2.0, 2.0, 1.0], [9, 9, 9]) == [0, 1, 2]  # 平局按下标
    assert rp.order_for("heat", [0, 0, 0], [1, 3, 3]) == [1, 2, 0]
    assert rp.order_for("idx", [5, 4, 3], [1, 1, 1]) == [0, 1, 2]


def test_resident_sets_keep_per_layer():
    U = [[3.0, 1.0, 2.0], [0.0, 5.0, 1.0]]
    H = [[10, 30, 20], [7, 7, 9]]
    sets = rp.resident_sets(U, H, keep=2)
    assert sets["u"] == [[0, 2], [1, 2]]
    assert sets["heat"] == [[1, 2], [2, 0]]  # 第二层命中平局 7=7 按下标
    assert sets["idx"] == [[0, 1], [0, 1]]


def test_adjudicate_support():
    per = {"u": [1.0] * 16, "heat": [1.2] * 16, "idx": [1.1] * 16}
    adj = rp.adjudicate(per)
    assert adj["verdict"] == "支持 u_e"
    assert adj["strictly_lower_layers"]["u"] == 16


def test_adjudicate_refutation_by_heat():
    per = {"u": [1.2] * 16, "heat": [1.0] * 16, "idx": [1.3] * 16}
    assert rp.adjudicate(per)["verdict"] == "否证"


def test_adjudicate_untriggered_when_close():
    per = {"u": [1.0] * 16, "heat": [1.01] * 16, "idx": [1.01] * 16}
    assert rp.adjudicate(per)["verdict"].startswith("判据未触发")


def test_adjudicate_indiff_not_strictly_lower():
    per = {"u": [1.0] * 16, "heat": [1.0 + 5e-10] * 16, "idx": [2.0] * 16}
    adj = rp.adjudicate(per)
    assert adj["strictly_lower_layers"]["u"] == 0  # 差 <= 1e-9 不算严格更低


def test_adjudicate_needs_12_layers():
    per = {"u": [1.0] * 11 + [2.0] * 5,
           "heat": [1.2] * 16, "idx": [1.2] * 16}
    # 均值 u=1.3125 vs 1.2：u 均值并不低 ⇒ 不支持（层数与均值标准须同时满足）
    assert rp.adjudicate(per)["support_criteria_met"] is False
