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
    """Compute any slope, chaining the previous ones from k1."""
    value = rk4._k1(function, t_n, y_n)
    for next_slope in slopes_with_step[:all_slopes.index(slope)]:
        value = next_slope(function, t_n, y_n, value, h)
    return value

def call_alone(slope, function, t_n, y_n, h=0.5):
    """Call one slope only, with a dummy previous slope, to test its own checks."""
    if slope is rk4._k1:
        return slope(function, t_n, y_n)
    return slope(function, t_n, y_n, 1, h)

def f_cubic(t, y):
    """dy/dt = t^3."""
    return t**3

def rk4_step(function, t_n, y_n, h):
    """Call yn1 with the arguments in the usual order."""
    return rk4._yn1(y_n, h, function, t_n)

def f_cauchy(t, y):
    """dy/dt = y - t^2 + 1, with y(0) = 0.5."""
    return y - t**2 + 1

def exact_cauchy(t):
    """Exact solution of f_cauchy."""
    return (t + 1)**2 - 0.5 * np.exp(t)

all_slopes = [rk4._k1, rk4._k2, rk4._k3, rk4._k4]
slopes_with_step = [rk4._k2, rk4._k3, rk4._k4]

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
        call_alone(slope, function, 0, 1)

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
        call_alone(slope, f_sum, t_n, y_n)

@pytest.mark.parametrize("slope", all_slopes)
@pytest.mark.parametrize("function", [
    lambda: 1,
    lambda t: t,
    lambda t, y, z: t,
])
def test_slopesparameters(slope, function):
    """Test that the function needs exactly two parameters."""
    with pytest.raises(AttributeError, match="two parameters"):
        call_alone(slope, function, 0, 1)

@pytest.mark.parametrize("slope", slopes_with_step)
@pytest.mark.parametrize("h", ["0.5", None, [0.5]])
def test_slopessteptype(slope, h):
    """Test the type condition on the step."""
    with pytest.raises(TypeError, match="step is not of right type"):
        call_alone(slope, f_sum, 0, 1, h)

@pytest.mark.parametrize("slope", slopes_with_step)
@pytest.mark.parametrize("h", [0, 0.0, -1, -0.5, np.float64(-2)])
def test_slopesstepvalue(slope, h):
    """Test that the step must be strictly positive."""
    with pytest.raises(ValueError, match="strictly positive"):
        call_alone(slope, f_sum, 0, 1, h)

@pytest.mark.parametrize(("slope", "expected"), [
    (rk4._k2, 3.75),
    (rk4._k3, 3.75),
    (rk4._k4, 6.5),
])
def test_slopesgivenslope(slope, expected):
    """Test that each slope uses the previous slope given as argument."""
    assert slope(f_sum, 0, 1, 10, 0.5) == pytest.approx(expected)

# =========================
#          Y_{n+1}
# =========================

@pytest.mark.parametrize(("function", "t_n", "y_n", "h", "expected"), [
    (f_constant, 0, 1, 0.5, 2.5),
    (f_time, 1, 0, 2, 4),
    (f_exponential, 0, 1, 1, 65 / 24),
    (f_decay, 0, 1, 0.5, 0.375),
    (f_sum, 0, 1, 0.5, 1.796875),
    (f_sum, -1.5, -2, 1, -2 - 31.625 / 6),
    (f_product, 1, 2, 0.2, 2 + 0.2 / 6 * 14.764288),
    (f_exponential, 0, 0, 1, 0),
])
def test_yn1result(function, t_n, y_n, h, expected):
    """Test the value of y at step n+1."""
    assert rk4_step(function, t_n, y_n, h) == pytest.approx(expected)

@pytest.mark.parametrize(("function", "y_n", "h", "expected"), [
    (f_exponential, np.array([1, 2]), 1, [65 / 24, 65 / 12]),
    (f_sum, np.array([1.0, -2.0]), 0.5, [1.796875, -2 - 13.78125 / 12]),
    (f_oscillator, np.array([1.0, 0.0]), 0.5, [1 - 1.46875 / 12, -5.75 / 12]),
])
def test_yn1arrayresult(function, y_n, h, expected):
    """Test the value of y at step n+1 when y_n is an array."""
    assert rk4_step(function, 0, y_n, h) == pytest.approx(np.array(expected))

def test_yn1arrayshape():
    """Test that the new state has the shape of y_n and y_n is not modified."""
    state = np.arange(13, dtype=float)
    result = rk4_step(f_decay, 0, state, 0.1)
    assert result.shape == state.shape
    assert np.array_equal(state, np.arange(13, dtype=float))

@pytest.mark.parametrize(("t_n", "y_n", "h"), [
    (0, 0, 1),
    (1, 2, 0.5),
    (-2, 1, 3),
])
def test_yn1exactcubic(t_n, y_n, h):
    """Test that RK4 is exact when dy/dt is a polynomial in t of degree 3."""
    expected = y_n + ((t_n + h)**4 - t_n**4) / 4
    assert rk4_step(f_cubic, t_n, y_n, h) == pytest.approx(expected)

def test_yn1evaluations():
    """Test that one step evaluates the function exactly four times."""
    times = []

    def f_counted(t, y):
        times.append(t)
        return y

    rk4_step(f_counted, 0, 1, 0.5)
    assert times == [0, 0.25, 0.25, 0.5]

def test_yn1order():
    """Test the fourth order: halving the step divides the error by about 16."""
    errors = []
    for number_of_steps in (20, 40):
        h = 1 / number_of_steps
        y = 1
        for step in range(number_of_steps):
            y = rk4_step(f_sum, step * h, y, h)
        errors.append(abs(y - (2 * np.e - 2)))      # Exact: y(t) = 2e^t - t - 1
    assert errors[0] / errors[1] == pytest.approx(16, rel=0.1)

@pytest.mark.parametrize(("function", "t_n", "y_n", "h", "error", "message"), [
    ("test", 0, 1, 0.5, TypeError, "not a function"),
    (f_sum, "0", 1, 0.5, TypeError, "invalid type"),
    (f_sum, 0, [1, 2], 0.5, TypeError, "invalid type"),
    (lambda t: t, 0, 1, 0.5, AttributeError, "two parameters"),
    (f_sum, 0, 1, "0.5", TypeError, "step is not of right type"),
    (f_sum, 0, 1, 0, ValueError, "strictly positive"),
    (f_sum, 0, 1, -0.5, ValueError, "strictly positive"),
])
def test_yn1errors(function, t_n, y_n, h, error, message):
    """Test that the checks made by the slopes also protect yn1."""
    with pytest.raises(error, match=message):
        rk4_step(function, t_n, y_n, h)

# =========================
#          SOLVER
# =========================

@pytest.mark.parametrize(("n", "y_n", "h", "function", "t_n", "expected"), [
    (4, 1, 0.5, f_constant, 0, [1, 2.5, 4, 5.5, 7]),
    (3, 0, 2, f_time, 1, [0, 4, 12, 24]),           # t must move at each step
    (3, 1, 1, f_exponential, 0, [1, 65 / 24, (65 / 24)**2, (65 / 24)**3]),
    (1, 1, 0.5, f_sum, 0, [1, 1.796875]),
])
def test_solverresult(n, y_n, h, function, t_n, expected):
    """Test all the values returned by the solver."""
    assert rk4.solver(n, y_n, h, function, t_n) == pytest.approx(expected)

def test_solverreference():
    """Test against the RK4 table of Burden & Faires and the exact solution."""
    results = rk4.solver(5, 0.5, 0.2, f_cauchy, 0)
    reference = [0.5, 0.8292933, 1.2140762, 1.6489220, 2.1272027, 2.6408227]
    exact = [exact_cauchy(0.2 * index) for index in range(6)]
    assert results == pytest.approx(reference, abs=1e-7)
    assert results == pytest.approx(exact, abs=1e-4)

def test_solverarray():
    """Test one period of the oscillator against x = cos(t), v = -sin(t)."""
    state = np.array([1.0, 0.0])
    h = 2 * np.pi / 100
    results = rk4.solver(100, state, h, f_oscillator, 0)
    times = h * np.arange(101)
    exact = np.column_stack((np.cos(times), -np.sin(times)))
    assert len(results) == 101
    assert np.stack(results) == pytest.approx(exact, abs=1e-5)
    assert np.array_equal(state, [1.0, 0.0])        # y_n is not modified

@pytest.mark.parametrize(("function", "y_0", "exact"), [
    (f_exponential, 1, np.exp),
    (f_cauchy, 0.5, exact_cauchy),
])
def test_solverlocalerror(function, y_0, exact):
    """Test that the error of one step is in h^5: halving h divides it by 32."""
    errors = []
    for h in (0.1, 0.05):
        result = rk4.solver(1, y_0, h, function, 0)[-1]
        errors.append(abs(result - exact(h)))
    assert errors[0] / errors[1] == pytest.approx(32, rel=0.1)

@pytest.mark.parametrize("n", ["5", 2.5, 5.0, None, True])
def test_solverntype(n):
    """Test that n must be an integer."""
    with pytest.raises(TypeError, match="n must be an integer"):
        rk4.solver(n, 1, 0.5, f_sum, 0)

@pytest.mark.parametrize("n", [0, -1, -3])
def test_solvernvalue(n):
    """Test that n must be at least 1."""
    with pytest.raises(ValueError, match="n must be greater or equal to 1"):
        rk4.solver(n, 1, 0.5, f_sum, 0)

@pytest.mark.parametrize(("y_n", "h", "function", "t_n", "error", "message"), [
    (1, 0.5, "test", 0, TypeError, "not a function"),
    (1, 0.5, f_sum, "0", TypeError, "invalid type"),
    ([1, 2], 0.5, f_sum, 0, TypeError, "invalid type"),
    (1, 0.5, lambda t: t, 0, AttributeError, "two parameters"),
    (1, "0.5", f_sum, 0, TypeError, "step is not of right type"),
    (1, 0, f_sum, 0, ValueError, "strictly positive"),
    (1, -0.5, f_sum, 0, ValueError, "strictly positive"),
])
def test_solvererrors(y_n, h, function, t_n, error, message):
    """Test that the checks of the underlying functions also protect the solver."""
    with pytest.raises(error, match=message):
        rk4.solver(3, y_n, h, function, t_n)
