# SPDX-License-Identifier: MIT
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import run_h4_latency as rh


def test_build_schedule_deterministic_and_complete():
    s1 = rh.build_schedule()
    s2 = rh.build_schedule()
    assert s1 == s2  # 同种子确定性
    assert len(s1) == 4 * 9 * 3
    for keep in (8, 16, 24, 32):
        sub = [x for x in s1 if x["keep"] == keep]
        assert sorted({x["block"] for x in sub}) == list(range(9))
        for b in range(9):
            assert sorted(x["strategy"] for x in sub if x["block"] == b) == ["heat", "idx", "u"]


def test_check_version_lock():
    assert rh.check_version_lock("2.15.0+cu132", "13.2", "580.196.07", 12, "eager") == []
    assert rh.check_version_lock("2.0.0", "13.2", "580.196.07", 12, "eager")
    assert rh.check_version_lock("2.15.0+cu132", "13.2", "580.196.07", 8, "eager")


def _blocks(base, n=9, toks=128):
    return [[base + 0.001 * i for i in range(toks)] for _ in range(n)]


def test_two_level_and_token_only_ci_bracket_point():
    blocks = _blocks(0.3)
    point, lo, hi = rh.two_level_bootstrap_ci(blocks, B=200, seed=20261227)
    assert lo <= point <= hi
    point2, lo2, hi2 = rh.token_only_bootstrap_ci(blocks, B=200, seed=20261227)
    assert lo2 <= point2 <= hi2


def test_paired_rel_diff_ci():
    diff, lo, hi = rh.paired_rel_diff_ci(_blocks(0.30), _blocks(0.32), B=200, seed=20261227)
    assert diff < 0 and lo <= hi


def test_decide_anchor_support_negation_untriggered():
    # 支持：u 低于两者 ≥5% 且 CI 上界 < 0
    assert rh.decide_anchor(0.29, 0.32, 0.31, (-0.09, -0.12, -0.05), (-0.06, -0.09, -0.03),
                            (0.10, 0.06, 0.14), (0.07, 0.04, 0.10)) == "支持"
    # 否证：heat 对称满足（diff 以 heat 为 a：(median_heat - median_u)/median_u < 0）
    assert rh.decide_anchor(0.32, 0.29, 0.31, (-0.09, -0.12, -0.05), (-0.03, -0.05, -0.01),
                            (-0.10, -0.14, -0.06), (-0.07, -0.10, -0.04)) == "否证"
    # 判据未触发：中位方向对但 CI 上界 ≥ 0
    assert rh.decide_anchor(0.29, 0.32, 0.31, (-0.09, -0.12, 0.02), (-0.06, -0.09, -0.03),
                            (0.10, 0.06, 0.14), (0.07, 0.04, 0.10)) == "判据未触发（PROTOCOL §6）"
