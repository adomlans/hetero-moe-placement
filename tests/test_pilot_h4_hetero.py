# SPDX-License-Identifier: MIT
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import pilot_h4_hetero as ph


def test_position_map():
    assert ph.position_map([3, 1, 7]) == {3: 0, 1: 1, 7: 2}


def test_miss_rate():
    assert ph.miss_rate(10, 100) == 0.1
    assert ph.miss_rate(5, 0) == 0.0


def test_summarize_median_iqr():
    s = ph.summarize([1.0, 2.0, 3.0, 4.0])
    assert s["n"] == 4 and s["median"] == 2.5 and s["q1"] == 1.75 and s["q3"] == 3.25


def test_aggregate_groups_and_medians():
    recs = [
        {"phase": "h4_pilot", "seg": 0, "strategy": "u", "keep": 16, "decode_median_s": 0.10,
         "decode_elapsed_s": 12.8, "prefill_miss_rate": 0.5, "prefill_transfer_bytes": 100,
         "prefill_transfer_s": 0.2, "cuda_max_memory_allocated": 1000, "peak_rss_kb": 2000},
        {"phase": "h4_pilot", "seg": 0, "strategy": "u", "keep": 16, "decode_median_s": 0.12,
         "decode_elapsed_s": 14.4, "prefill_miss_rate": 0.6, "prefill_transfer_bytes": 120,
         "prefill_transfer_s": 0.3, "cuda_max_memory_allocated": 1100, "peak_rss_kb": 2100},
        {"phase": "other", "seg": 0, "strategy": "u", "keep": 16},
    ]
    agg = ph.aggregate(recs)
    assert list(agg) == ["0/u/keep16"]
    assert agg["0/u/keep16"]["runs"] == 2
    assert agg["0/u/keep16"]["decode_median_s_across_runs"]["median"] == 0.11
    assert agg["0/u/keep16"]["prefill_miss_rate_median"] == 0.55


def test_decode_total_hits():
    assert ph.decode_total_hits(128, 16, 8) == 16384
    assert ph.decode_total_hits(1, 16, 8) == 128
