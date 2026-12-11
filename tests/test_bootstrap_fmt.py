from slotcourse.bootstrap import Interval


def test_fmt_one_decimal_when_bounds_clear_zero():
    assert Interval(0.123, 0.101, 0.145).fmt() == "12.3 [10.1, 14.5]"


def test_fmt_adds_decimal_when_bound_rounds_to_zero():
    # -0.0004 * 100 = -0.04 would print as "-0.0", hiding the sign of the bound.
    assert Interval(-0.004, -0.008, -0.0004).fmt() == "-0.40 [-0.80, -0.04]"


def test_fmt_adds_decimal_for_positive_bound_near_zero():
    assert Interval(0.001, -0.0002, 0.002).fmt() == "0.10 [-0.02, 0.20]"
