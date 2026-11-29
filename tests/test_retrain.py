import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pytest
from mp230.retrain import psi, should_promote


def test_psi_is_zero_for_equal_distributions():
    values = np.arange(100)
    assert psi(values, values) == pytest.approx(0.0)


def test_psi_captures_extreme_out_of_range_shift():
    assert psi(np.arange(100), np.arange(100) + 1000) > 1


def test_promotion_threshold_includes_exact_15_percent():
    assert should_promote(100, 85)
    assert not should_promote(100, 85.01)
