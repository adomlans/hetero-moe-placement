# SPDX-License-Identifier: MIT
"""src/hetero_moe/pricing.py 的 CPU 纯逻辑测试（零 GPU · 零权重 · 标准库 + pytest）。"""
import random

from hetero_moe.pricing import (
    BASE, ORDER_NAMES, N_IDX, N_ORDER, fmt1, inversions, make_instance,
    nz, opt_brute_cost, opt_dp_cost, orders, pack_by_order, scan_cell, vals_for,
)


def test_dp_matches_brute_on_small_instances():
    rng = random.Random(1234)
    for _ in range(40):
        E = rng.randint(1, 8)
        wts = [rng.randint(1, 6) for _ in range(E)]
        vals = [rng.uniform(0.1, 3.0) for _ in range(E)]
        cap = rng.randint(0, sum(wts))
        assert abs(opt_dp_cost(vals, wts, cap) - opt_brute_cost(vals, wts, cap)) < 1e-9


def test_dp_negative_cap_is_inf():
    assert opt_dp_cost([1.0], [1], -1) == float("inf")


def test_orders_shape_and_identity_order():
    vals = [3.0, 1.0, 2.0]
    freq = [0.5, 0.3, 0.2]
    wts = [1, 2, 1]
    got = orders(vals, freq, wts)
    assert [name for name, _ in got] == list(ORDER_NAMES)
    assert dict(got)[N_IDX] == [0, 1, 2]
    assert dict(got)[N_ORDER] == [0, 2, 1]  # 目标值降序


def test_pack_by_order_respects_capacity():
    wts = [3, 1, 2, 2]
    gpu = pack_by_order(wts, 4, [0, 1, 2, 3])
    assert sum(wts[i] for i in gpu) <= 4
    assert gpu == [0, 1]


def test_vals_for_A_is_u_and_B_is_freq_times_u():
    freq, u = [0.5, 0.5], [2.0, 4.0]
    assert vals_for("A", freq, u) == [2.0, 4.0]
    assert vals_for("B", freq, u) == [1.0, 2.0]


def test_make_instance_freq_sums_to_one():
    rng = random.Random(7)
    wts, freq, u = make_instance(rng, 8, 4, 64.0)
    assert len(wts) == len(freq) == len(u) == 8
    assert abs(sum(freq) - 1.0) < 1e-12
    assert all(w >= BASE // 4 for w in wts)  # rho 幂下界不为负


def test_nz_zero_window():
    assert nz(4e-5) == 0.0 and nz(-4e-5) == 0.0 and nz(6e-5) == 6e-5


def test_scan_cell_is_deterministic():
    ctr1, ctr2 = {"brute": 0}, {"brute": 0}
    r1 = scan_cell(8, 4, 0.35, 3, 42, 64.0, ctr1)
    r2 = scan_cell(8, 4, 0.35, 3, 42, 64.0, ctr2)
    assert r1 == r2
    assert ctr1["brute"] == ctr2["brute"] > 0
    for obj in ("A", "B"):
        assert 0.0 <= r1[obj][5] <= 1.0  # 单价序=最优 占比
        assert fmt1(r1[obj], 8, 4, 0.35, 3).startswith("| %s |" % ("A(sum u_e)" if obj == "A" else "B(sum hit*u_e)"))


def test_inversions():
    assert inversions([1, 2, 3]) == 0
    assert inversions([3, 2, 1]) == 3
