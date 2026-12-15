#!/usr/bin/env python3
"""Environment equations testing.

Author: Adrien Delmas
Date: 15/12/2026
Description: Testing all of the functions for the environment
             modelisation.
"""

# Libraries
import numpy as np
import pytest

import dof_3.environment as env

# --- Set of examples for testing ---

R0 = 6356766.0  # m, effective Earth radius of the US76

# (Z geometric in m, H geopotential in m). Reference values from the
# US76 (layer limits and top of the model), rounded to the metre.
REFERENCE_POINTS = [
    (0.0, 0.0),
    (10000.0, 9984.0),
    (11019.0, 11000.0),
    (86000.0, 84852.0),
]

# Valid numeric types for the two arguments.
VALID_NUMBERS = [
    100.0,
    100,
    np.float64(100.0),
    np.float32(100.0),
    np.int64(100),
]

# Invalid types (bool is refused on purpose).
INVALID_TYPES = ["1000", [1000], (1000,), True, False, 1 + 2j, {"Z": 1}]

# Altitudes covering the whole range of the model.
ALTITUDES = [0.0, 1.0, 500.0, 5000.0, 11000.0, 32000.0, 86000.0, 1.0e6]

# =========================
#         CONVERSION
# =========================

def test_geometric_to_geopotential_reference_values():
    """H(Z) matches the reference values within the table rounding."""
    for z, h in REFERENCE_POINTS:
        assert env.altitude_conversion(Z=z, H=None) == pytest.approx(
            h, abs=1.0)


def test_geopotential_to_geometric_reference_values():
    """Z(H) matches the reference values within the table rounding."""
    for z, h in REFERENCE_POINTS:
        assert env.altitude_conversion(Z=None, H=h) == pytest.approx(
            z, abs=1.0)


def test_formula_geometric_to_geopotential():
    """H = r0 * Z / (r0 + Z) is respected exactly."""
    z = 25000.0
    assert env.altitude_conversion(Z=z, H=None) == pytest.approx(
        R0 * z / (R0 + z), rel=1e-12)


def test_formula_geopotential_to_geometric():
    """Z = r0 * H / (r0 - H) is respected exactly."""
    h = 25000.0
    assert env.altitude_conversion(Z=None, H=h) == pytest.approx(
        R0 * h / (R0 - h), rel=1e-12)


def test_zero_is_a_fixed_point():
    """Sea level is the same in both altitude systems."""
    assert env.altitude_conversion(Z=0, H=None) == 0
    assert env.altitude_conversion(Z=None, H=0) == 0


@pytest.mark.parametrize("altitude", ALTITUDES)
def test_round_trip_geometric_first(altitude):
    """Z -> H -> Z gives back the initial value."""
    h = env.altitude_conversion(Z=altitude, H=None)
    assert env.altitude_conversion(Z=None, H=h) == pytest.approx(
        altitude, rel=1e-9)


@pytest.mark.parametrize("altitude", ALTITUDES[:-1])
def test_round_trip_geopotential_first(altitude):
    """H -> Z -> H gives back the initial value."""
    z = env.altitude_conversion(Z=None, H=altitude)
    assert env.altitude_conversion(Z=z, H=None) == pytest.approx(
        altitude, rel=1e-9)


def test_geopotential_is_below_geometric():
    """H < Z for any positive altitude."""
    for z in ALTITUDES[1:]:
        assert env.altitude_conversion(Z=z, H=None) < z


def test_geopotential_is_increasing():
    """The conversion H(Z) is strictly increasing."""
    h_values = [env.altitude_conversion(Z=z, H=None) for z in ALTITUDES]
    assert all(a < b for a, b in zip(h_values, h_values[1:], strict=False))


def test_small_altitude_difference():
    """Near the ground, H and Z differ by about Z^2 / r0."""
    z = 100.0
    assert z - env.altitude_conversion(Z=z, H=None) == pytest.approx(
        z**2 / R0, rel=1e-2)


def test_difference_at_86_km():
    """At 86 km the geometric and geopotential altitudes differ by 1.15 km."""
    h = env.altitude_conversion(Z=86000.0, H=None)
    assert 86000.0 - h == pytest.approx(1148.0, abs=1.0)


@pytest.mark.parametrize("value", VALID_NUMBERS)
def test_accepted_number_types(value):
    """int, float and numpy numbers are accepted for both arguments."""
    assert np.isfinite(env.altitude_conversion(Z=value, H=None))
    assert np.isfinite(env.altitude_conversion(Z=None, H=value))


def test_int_and_float_give_same_result():
    """The type of a number does not change the result."""
    assert env.altitude_conversion(Z=1000, H=None) == pytest.approx(
        env.altitude_conversion(Z=1000.0, H=None), rel=1e-12)


def test_returns_a_number():
    """The result is a real number, not None nor an array."""
    result = env.altitude_conversion(Z=1000.0, H=None)
    assert isinstance(result, (float, np.floating))


def test_upper_limit_of_geopotential_is_accepted():
    """H = r0 - 0.001 is the last accepted value."""
    assert np.isfinite(env.altitude_conversion(Z=None, H=R0 - 0.001))


def test_large_geometric_height_is_accepted():
    """No upper bound on Z, and H stays below r0."""
    h = env.altitude_conversion(Z=1.0e12, H=None)
    assert 0 < h < R0


def test_inputs_are_not_modified():
    """Calling the function does not alter its arguments or constants."""
    r0_before = env.env_const.ro
    z = 1234.5
    env.altitude_conversion(Z=z, H=None)
    assert z == 1234.5
    assert env.env_const.ro == r0_before

def test_both_none_raises():
    """No altitude given: the direction is undefined."""
    with pytest.raises(ValueError, match="both"):
        env.altitude_conversion(Z=None, H=None)


@pytest.mark.parametrize(("z", "h"), [(1000.0, 1000.0), (0, 0), (5.0, 7)])
def test_both_numbers_raises(z, h):
    """Both altitudes given: the direction is undefined."""
    with pytest.raises(ValueError, match="both"):
        env.altitude_conversion(Z=z, H=h)


@pytest.mark.parametrize("bad", INVALID_TYPES)
def test_wrong_type_geometric_raises(bad):
    """Z of a wrong type raises a TypeError."""
    with pytest.raises(TypeError):
        env.altitude_conversion(Z=bad, H=None)


@pytest.mark.parametrize("bad", INVALID_TYPES)
def test_wrong_type_geopotential_raises(bad):
    """H of a wrong type raises a TypeError."""
    with pytest.raises(TypeError):
        env.altitude_conversion(Z=None, H=bad)


@pytest.mark.parametrize("bad", INVALID_TYPES)
def test_wrong_type_on_the_unused_argument_raises(bad):
    """The type is checked on both arguments, even the one to be ignored."""
    with pytest.raises(TypeError):
        env.altitude_conversion(Z=1000.0, H=bad)


@pytest.mark.parametrize("negative", [-1.0, -1, -1e-9, -1000.0, -R0])
def test_negative_geometric_raises(negative):
    """A negative geometric height is out of interval."""
    with pytest.raises(ValueError, match="interval"):
        env.altitude_conversion(Z=negative, H=None)


@pytest.mark.parametrize("negative", [-1.0, -1, -1e-9, -1000.0])
def test_negative_geopotential_raises(negative):
    """A negative geopotential altitude is out of interval."""
    with pytest.raises(ValueError, match="interval"):
        env.altitude_conversion(Z=None, H=negative)


@pytest.mark.parametrize("too_high", [R0, R0 - 0.0001, R0 + 1.0, 2 * R0, 1e9])
def test_geopotential_too_high_raises(too_high):
    """H >= r0 would divide by zero or give a negative height."""
    with pytest.raises(ValueError, match="interval"):
        env.altitude_conversion(Z=None, H=too_high)


NAN_VALUES = [float("nan"), np.nan, np.float32("nan"), np.float64("nan")]


@pytest.mark.parametrize("nan", NAN_VALUES)
def test_nan_geometric_raises(nan):
    """A nan geometric height is refused."""
    with pytest.raises(ValueError, match="nan"):
        env.altitude_conversion(Z=nan, H=None)


@pytest.mark.parametrize("nan", NAN_VALUES)
def test_nan_geopotential_raises(nan):
    """A nan geopotential altitude is refused."""
    with pytest.raises(ValueError, match="nan"):
        env.altitude_conversion(Z=None, H=nan)


def test_error_message_gives_the_value():
    """The interval error shows the faulty value."""
    with pytest.raises(ValueError, match="-5"):
        env.altitude_conversion(Z=-5.0, H=None)

