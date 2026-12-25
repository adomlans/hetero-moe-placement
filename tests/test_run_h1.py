# SPDX-License-Identifier: MIT
"""scripts/run_h1.py 纯逻辑测试（零 torch、零权重、零 GPU）。"""
import importlib.util
import os

spec = importlib.util.spec_from_file_location(
    "run_h1", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "..", "scripts", "run_h1.py"))
h1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(h1)


def _fake_layerkl():
    """16 层假件：胜负按冻结选序，u 胜层 u 更低、热度胜层 heat 更低。"""
    rows = []
    for l in range(16):
        rows.append({"strategy": "u", "l": l, "keep": [100 * l + e for e in range(16)],
                     "kl": 0.001 if l in h1.U_WIN_LAYERS else 0.002})
        rows.append({"strategy": "heat", "l": l, "keep": [200 * l + e for e in range(16)],
                     "kl": 0.002 if l in h1.U_WIN_LAYERS else 0.001})
    return rows


def test_build_arms_hybrid_picks_w256_winner():
    arms = h1.build_arms(_fake_layerkl(), L=16, E=3200)
    for l in range(16):
        want = "u" if l in h1.U_WIN_LAYERS else "heat"
        assert arms["hybrid"][l] == _fake_layerkl()[2 * l + (0 if want == "u" else 1)]["keep"]
    assert arms["u"][3] == _fake_layerkl()[6]["keep"]


def test_build_arms_rejects_mismatched_winner():
    rows = _fake_layerkl()
    rows[0]["kl"], rows[1]["kl"] = 0.002, 0.001  # 层 0 实际 heat 胜，与冻结不符
    try:
        h1.build_arms(rows, L=16, E=3200)
    except ValueError:
        return
    raise AssertionError("冻结选序不符时未抛错")


def test_build_arms_rejects_short_keep():
    rows = _fake_layerkl()
    rows[0]["keep"] = rows[0]["keep"][:15]
    try:
        h1.build_arms(rows, L=16, E=3200)
    except ValueError:
        return
    raise AssertionError("keep 不足 16 时未抛错")


def test_adjudicate_h1_triggers_when_hybrid_wins_disagreements():
    per = {"u": [0.002] * 16, "heat": [0.002] * 16, "hybrid": [0.001] * 16}
    adj = h1.adjudicate_h1(per)
    assert adj["criteria_met"] and adj["verdict"].startswith("H1 判据触发")
    assert adj["disagreement_beats_vs_u"] == 8 and adj["disagreement_beats_vs_heat"] == 8


def test_adjudicate_h1_untriggered_when_few_disagreement_beats():
    per = {"u": [0.002] * 16, "heat": [0.002] * 16, "hybrid": [0.001] * 5 + [0.003] * 11}
    adj = h1.adjudicate_h1(per)  # 均值更低但分歧层胜数不足
    assert not adj["criteria_met"] and adj["verdict"] == "H1 判据未触发"


def test_adjudicate_h1_indiff_not_counted():
    per = {"u": [0.002] * 16, "heat": [0.002] * 16,
           "hybrid": [0.002 - 5e-10] * 16}
    assert not h1.adjudicate_h1(per)["criteria_met"]
