import pytest

from stage1.stats import sign_test_two_sided, wilson_interval


def test_wilson_matches_reference_values() -> None:
    p, lo, hi = wilson_interval(50, 52)
    assert p == pytest.approx(0.9615, abs=1e-4)
    assert lo == pytest.approx(0.870, abs=2e-3)
    assert hi == pytest.approx(0.989, abs=2e-3)


def test_wilson_boundaries_stay_in_unit_interval() -> None:
    _, lo, hi = wilson_interval(0, 20)
    assert lo == 0.0 and 0.0 < hi < 0.25
    _, lo, hi = wilson_interval(20, 20)
    assert hi == 1.0 and 0.75 < lo < 1.0


def test_wilson_rejects_invalid_input() -> None:
    with pytest.raises(ValueError):
        wilson_interval(1, 0)
    with pytest.raises(ValueError):
        wilson_interval(5, 4)


def test_sign_test_pairwise_result_is_not_significant() -> None:
    assert sign_test_two_sided(175, 159) == pytest.approx(0.412, abs=2e-3)


def test_sign_test_symmetry_and_extremes() -> None:
    assert sign_test_two_sided(10, 3) == sign_test_two_sided(3, 10)
    assert sign_test_two_sided(0, 0) == 1.0
    assert sign_test_two_sided(30, 0) < 1e-6
