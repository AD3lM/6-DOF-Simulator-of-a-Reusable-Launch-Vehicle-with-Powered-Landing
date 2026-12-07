#!/usr/bin/env python3
"""K4 differential equation solver testing.

Author: Adrien Delmas
Date: 07/12/2026
Description: Testing all of the functions making the solver works.
"""

# Libraries
import numpy as np
import pytest

import tools.diff_eq_solv as rk4


# --- Set of examples for testing ---
def f_constant(t, y):
    """dy/dt = 3."""
    return 3

def f_time(t, y):
    """dy/dt = t."""
    return t

def f_exponential(t, y):
    """dy/dt = y."""
    return y

def f_decay(t, y):
    """dy/dt = -2y."""
    return -2 * y

def f_sum(t, y):
    """dy/dt = t + y."""
    return t + y

def f_product(t, y):
    """dy/dt = ty."""
    return t * y

def f_oscillator(t, y):
    """Harmonic oscillator: y = [x, v], dx/dt = v, dv/dt = -x."""
    return np.array([y[1], -y[0]])

def call_slope(slope, function, t_n, y_n, h=0.5):
    """Call any slope, k1 being the only one without a step."""
    if slope is rk4.k1:
        return slope(function, t_n, y_n)
    return slope(function, t_n, y_n, h)

all_slopes = [rk4.k1, rk4.k2, rk4.k3, rk4.k4]
slopes_with_step = [rk4.k2, rk4.k3, rk4.k4]

# =========================
#          SLOPES
# =========================

@pytest.mark.parametrize(("function", "t_n", "y_n", "h", "expected"), [
    (f_constant, 0, 1, 0.5, [3, 3, 3, 3]),
    (f_time, 1, 0, 2, [1, 2, 2, 3]),
    (f_exponential, 0, 1, 1, [1, 1.5, 1.75, 2.75]),
    (f_decay, 0, 1, 0.5, [-2, -1, -1.5, -0.5]),
    (f_sum, 0, 1, 0.5, [1, 1.5, 1.625, 2.3125]),
    (f_product, 1, 2, 0.2, [2, 2.42, 2.4662, 2.991888]),
    (f_sum, -1.5, -2, 1, [-3.5, -4.75, -5.375, -7.875]),
    (f_exponential, 0, 0, 1, [0, 0, 0, 0]),
])
def test_slopesresult(function, t_n, y_n, h, expected):
    """Test the values of k1, k2, k3 and k4."""
    slopes = [call_slope(slope, function, t_n, y_n, h) for slope in all_slopes]
    assert slopes == pytest.approx(expected)

@pytest.mark.parametrize("slope", all_slopes)
def test_slopesnumpytypes(slope):
    """Test that numpy scalars are accepted."""
    result = call_slope(slope, f_sum, np.float64(0), np.int32(1), np.float32(0.5))
    expected = call_slope(slope, f_sum, 0, 1, 0.5)
    assert result == pytest.approx(expected)

@pytest.mark.parametrize(("function", "t_n", "y_n", "h", "expected"), [
    (f_exponential, 0, np.array([1, 2]), 1,
     [[1, 2], [1.5, 3], [1.75, 3.5], [2.75, 5.5]]),
    (f_sum, 0, np.array([1.0, -2.0]), 0.5,
     [[1, -2], [1.5, -2.25], [1.625, -2.3125], [2.3125, -2.65625]]),
    (f_oscillator, 0, np.array([1.0, 0.0]), 0.5,         # Coupled equations
     [[0, -1], [-0.25, -1], [-0.25, -0.9375], [-0.46875, -0.875]]),
])
def test_slopesarrayresult(function, t_n, y_n, h, expected):
    """Test the values of k1, k2, k3 and k4 when y_n is an array."""
    slopes = [call_slope(slope, function, t_n, y_n, h) for slope in all_slopes]
    assert np.stack(slopes) == pytest.approx(np.array(expected))

@pytest.mark.parametrize("slope", all_slopes)
def test_slopesarrayshape(slope):
    """Test that the slope has the shape of the state and y_n is not modified."""
    state = np.arange(13, dtype=float)      # Size of a 6-DOF state with mass
    result = call_slope(slope, f_decay, 0, state)
    assert result.shape == state.shape
    assert np.array_equal(state, np.arange(13, dtype=float))

@pytest.mark.parametrize("slope", all_slopes)
@pytest.mark.parametrize("function", ["test", None, 3])
def test_slopesnotfunction(slope, function):
    """Test the condition on the function."""
    with pytest.raises(TypeError, match="not a function"):
        call_slope(slope, function, 0, 1)

@pytest.mark.parametrize("slope", all_slopes)
@pytest.mark.parametrize(("t_n", "y_n"), [
    ("0", 1),
    (0, "1"),
    (None, 1),
    (0, None),
    (0, [1, 2]),                # A list is not an array
    (0, (1, 2)),
    (np.array([0, 1]), 1),      # Only y_n can be an array
])
def test_slopesargumentstype(slope, t_n, y_n):
    """Test the type condition on t_n and y_n."""
    with pytest.raises(TypeError, match="invalid type"):
        call_slope(slope, f_sum, t_n, y_n)

@pytest.mark.parametrize("slope", all_slopes)
@pytest.mark.parametrize("function", [
    lambda: 1,
    lambda t: t,
    lambda t, y, z: t,
])
def test_slopesparameters(slope, function):
    """Test that the function needs exactly two parameters."""
    with pytest.raises(AttributeError, match="two parameters"):
        call_slope(slope, function, 0, 1)

@pytest.mark.parametrize("slope", slopes_with_step)
@pytest.mark.parametrize("h", ["0.5", None, [0.5]])
def test_slopessteptype(slope, h):
    """Test the type condition on the step."""
    with pytest.raises(TypeError, match="step is not of right type"):
        slope(f_sum, 0, 1, h)

@pytest.mark.parametrize("slope", slopes_with_step)
@pytest.mark.parametrize("h", [0, 0.0, -1, -0.5, np.float64(-2)])
def test_slopesstepvalue(slope, h):
    """Test that the step must be strictly positive."""
    with pytest.raises(ValueError, match="strictly positive"):
        slope(f_sum, 0, 1, h)
