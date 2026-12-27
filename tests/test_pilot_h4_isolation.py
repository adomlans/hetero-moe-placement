# SPDX-License-Identifier: MIT
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import pilot_h4_isolation as pi


def test_ratio():
    assert pi.ratio(4.0, 2.0) == 2.0
    assert pi.ratio(0.0, 2.0) == 0.0
    assert pi.ratio(1.0, 0.0) is None
