#!/usr/bin/env python3
"""Core dynamics for a 3-DOF simulation testing.

Author: Adrien Delmas
Date: 09/12/2026
Description: Testing the implmentation of the 3-DOF simulation.
"""

# Libraries
import warnings

import numpy as np
import pytest

import dof_3.core as core
import tools.diff_eq_solv as rk4

# --- Set of examples for testing ---
G0 = 9.80665
M = 2.0

# Each case: (state, forces, g, m, expected derivative)
# state = [x, y, z, u, v, w], derivative = [u, v, w, fN/m, fE/m, fD/m + g]
CASE_REST_NO_FORCE_NO_GRAVITY = (
    [0, 0, 0, 0, 0, 0], [0, 0, 0], 0, M, [0, 0, 0, 0, 0, 0])
CASE_UNIFORM_MOTION = (
    [10, 20, -30, 1.5, -2.5, 3.5], [0, 0, 0], 0, M, [1.5, -2.5, 3.5, 0, 0, 0])
CASE_FREE_FALL = (
    [0, 0, -1000, 0, 0, 0], [0, 0, 0], G0, M, [0, 0, 0, 0, 0, G0])
CASE_HOVER = (
    [0, 0, -100, 0, 0, 0], [0, 0, -M * G0], G0, M, [0, 0, 0, 0, 0, 0])
CASE_CONSTANT_FORCE = (
    [1, 2, -3, 4, 5, 6], [10, -4, 6], G0, M, [4, 5, 6, 5, -2, 3 + G0])
CASE_INTEGER_G = (
    [0, 0, 0, 0, 0, 0], [2, 4, 6], 0, 2, [0, 0, 0, 1, 2, 3])

VALID_CASES = [
    CASE_REST_NO_FORCE_NO_GRAVITY,
    CASE_UNIFORM_MOTION,
    CASE_FREE_FALL,
    CASE_HOVER,
    CASE_CONSTANT_FORCE,
    CASE_INTEGER_G,
]

# Valid arguments of core_dynamic: free fall from 1000 m.
DEFAULT_ARGS = {
    "init_pos": [0, 0, -1000],
    "init_vel": [0, 0, 0],
    "init_time": 0,
    "step": 0.01,
    "forces": [0, 0, 0],
    "g0": G0,
    "mass": M,
    "time_max": 100,
}


def run_core(**overrides):
    """Call core_dynamic with the default arguments, some overridden."""
    return core.core_dynamic(**{**DEFAULT_ARGS, **overrides})


def free_fall_time(height, acceleration=G0):
    """Analytical time to fall from rest from a given height."""
    return np.sqrt(2 * height / acceleration)


# Interpolation: (z before, z after), the crossing of z = 0 is at
# fraction f = z_before / (z_before - z_after) of the way to the "after".
STATE_BEFORE = np.array([0.0, 2.0, -3.0, 1.0, 2.0, 3.0])
STATE_AFTER = np.array([4.0, 8.0, 1.0, 5.0, 6.0, 7.0])

# Zipfel-like initialisation: (V, chi, gamma) in radians
VELOCITY_ANGLES = [
    (1.0, 0.0, 0.0),
    (50.0, np.pi / 2, 0.0),
    (50.0, np.pi, 0.0),
    (50.0, -np.pi / 2, 0.0),
    (120.0, 0.3, 0.4),
    (120.0, -2.0, -0.7),
    (10.0, 1.0, -np.pi / 2),
    (10.0, 1.0, np.pi / 2),
]

# =========================
#    NEWTONIAN EQUATIONS
# =========================

@pytest.mark.parametrize(("state", "forces", "g", "m", "expected"),
                         VALID_CASES)
def test_newtonian_equations_values(state, forces, g, m, expected):
    """The derivative matches the hand-computed one."""
    result = core._newtonian_equations(
        0.0, np.array(state, dtype=float), forces, g, m)
    assert result == pytest.approx(expected)

@pytest.mark.parametrize(("state", "forces", "g", "m", "expected"),
                         VALID_CASES)
def test_newtonian_equations_output_format(state, forces, g, m, expected):
    """The output is a float ndarray of 6 components (what RK4 needs)."""
    result = core._newtonian_equations(
        0.0, np.array(state, dtype=float), forces, g, m)
    assert isinstance(result, np.ndarray)
    assert result.shape == (6,)
    assert result.dtype == np.float64

@pytest.mark.parametrize(("state", "forces", "g", "m", "expected"),
                         VALID_CASES)
def test_newtonian_equations_input_untouched(state, forces, g, m, expected):
    """The state and the forces given are not modified."""
    y = np.array(state, dtype=float)
    y_copy = y.copy()
    forces_copy = list(forces)
    core._newtonian_equations(0.0, y, forces, g, m)
    assert np.array_equal(y, y_copy)
    assert forces == forces_copy

@pytest.mark.parametrize("t", [0, 1, 123.4, -5])
def test_newtonian_equations_independent_of_time(t):
    """The model is autonomous: t does not change the result."""
    state, forces, g, m, expected = CASE_CONSTANT_FORCE
    result = core._newtonian_equations(
        t, np.array(state, dtype=float), forces, g, m)
    assert result == pytest.approx(expected)

@pytest.mark.parametrize("position", [[0, 0, 0], [1e3, -2e3, -5e4]])
def test_newtonian_equations_independent_of_position(position):
    """Flat Earth with constant g: the acceleration ignores the position."""
    state = np.array(position + [1.0, 2.0, 3.0])
    result = core._newtonian_equations(0.0, state, [1, 2, 3], G0, M)
    assert result[3:] == pytest.approx([0.5, 1.0, 1.5 + G0])

def test_newtonian_equations_works_with_ndarray_forces():
    """Forces given as an ndarray give the same result as a list."""
    state, forces, g, m, expected = CASE_CONSTANT_FORCE
    result = core._newtonian_equations(
        0.0, np.array(state, dtype=float), np.array(forces, dtype=float),
        g, m)
    assert result == pytest.approx(expected)

def test_newtonian_equations_with_solver():
    """Integration check: free fall follows h0 - g t^2 / 2."""
    t_end, h = 2.0, 0.1
    free_fall = rk4.solver(
        int(round(t_end / h)), np.array([0, 0, -1000.0, 0, 0, 0]), h,
        lambda t, y: core._newtonian_equations(t, y, [0, 0, 0], G0, M),
        0.0)
    assert free_fall[-1][2] == pytest.approx(-1000 + 0.5 * G0 * t_end**2)
    assert free_fall[-1][5] == pytest.approx(G0 * t_end)

# =========================
#   LINEAR INTERPOLATION
# =========================

def interpolate(f, extra_points=0):
    """Build the last two points so that z = 0 is at fraction f."""
    before = STATE_BEFORE.copy()
    after = STATE_AFTER.copy()
    before[2], after[2] = -f, 1 - f
    states = np.array([before + k for k in range(extra_points)]
                      + [before, after])
    times = np.arange(extra_points + 2, dtype=float) + 10.0
    expected_state = before + f * (after - before)
    expected_time = times[-2] + f * (times[-1] - times[-2])
    return states, times, expected_state, expected_time

@pytest.mark.parametrize("f", [0.1, 0.25, 0.5, 0.9])
def test_linear_interpolation_state(f):
    """The last state is moved to the crossing of the ground."""
    states, times, expected_state, _ = interpolate(f)
    new_states, _ = core._linear_interpolation(states, times)
    assert new_states[-1] == pytest.approx(expected_state)

@pytest.mark.parametrize("f", [0.1, 0.25, 0.5, 0.9])
def test_linear_interpolation_time(f):
    """The last time is moved to the instant of the crossing."""
    states, times, _, expected_time = interpolate(f)
    _, new_times = core._linear_interpolation(states, times)
    assert new_times[-1] == pytest.approx(expected_time)

@pytest.mark.parametrize("f", [0.1, 0.5, 0.9])
def test_linear_interpolation_altitude_is_zero(f):
    """Whatever the fraction, the interpolated altitude is zero."""
    states, times, _, _ = interpolate(f)
    new_states, _ = core._linear_interpolation(states, times)
    assert new_states[-1][2] == pytest.approx(0, abs=1e-12)

def test_linear_interpolation_keeps_previous_points():
    """Only the last point changes."""
    states, times, _, _ = interpolate(0.4, extra_points=3)
    states_copy, times_copy = states.copy(), times.copy()
    new_states, new_times = core._linear_interpolation(states, times)
    assert np.array_equal(new_states[:-1], states_copy[:-1])
    assert np.array_equal(new_times[:-1], times_copy[:-1])

def test_linear_interpolation_keeps_shapes():
    """The shapes of the history are unchanged."""
    states, times, _, _ = interpolate(0.4, extra_points=3)
    new_states, new_times = core._linear_interpolation(states, times)
    assert new_states.shape == (5, 6)
    assert new_times.shape == (5,)

def test_linear_interpolation_exactly_on_ground():
    """Last point already at z = 0: it is kept as it is."""
    states, times, _, _ = interpolate(1.0)
    expected_state, expected_time = states[-1].copy(), times[-1]
    new_states, new_times = core._linear_interpolation(states, times)
    assert new_states[-1] == pytest.approx(expected_state)
    assert new_times[-1] == pytest.approx(expected_time)

def test_linear_interpolation_exact_for_linear_motion():
    """Z = -5 + 5 t reaches the ground at t = 1 exactly."""
    states = np.array([[0, 0, -5 + 5 * t, 0, 0, 5] for t in (0.0, 0.8, 1.6)])
    times = np.array([0.0, 0.8, 1.6])
    new_states, new_times = core._linear_interpolation(states, times)
    assert new_times[-1] == pytest.approx(1.0)
    assert new_states[-1][2] == pytest.approx(0, abs=1e-12)

# =========================
#       CORE DYNAMIC
# =========================

@pytest.mark.parametrize("step", [0.1, 0.01])
def test_core_dynamic_free_fall_impact_time(step):
    """Free fall: the impact happens at t = sqrt(2 h0 / g)."""
    _, times = run_core(step=step)
    assert times[-1] == pytest.approx(free_fall_time(1000), abs=1e-3)

@pytest.mark.parametrize("step", [0.1, 0.01])
def test_core_dynamic_free_fall_impact_state(step):
    """Free fall: at impact z = 0, only w changes and w = g t."""
    states, times = run_core(step=step)
    assert states[-1][2] == pytest.approx(0, abs=1e-9)
    assert states[-1][5] == pytest.approx(G0 * times[-1], abs=1e-2)
    assert states[-1][[0, 1, 3, 4]] == pytest.approx(0, abs=1e-12)

def test_core_dynamic_free_fall_whole_history():
    """RK4 is exact for a polynomial: every step follows the parabola."""
    states, times = run_core(step=0.05)
    assert states[:-1, 2] == pytest.approx(
        -1000 + 0.5 * G0 * times[:-1]**2, abs=1e-6)
    assert states[:-1, 5] == pytest.approx(G0 * times[:-1], abs=1e-9)

def test_core_dynamic_history_format():
    """Histories are ndarrays, with one time for each state vector."""
    states, times = run_core()
    assert isinstance(states, np.ndarray)
    assert isinstance(times, np.ndarray)
    assert states.ndim == 2
    assert states.shape[1] == 6
    assert times.shape == (states.shape[0],)

def test_core_dynamic_history_starts_with_initial_condition():
    """The first point is the initial condition."""
    states, times = run_core(init_pos=[1, 2, -300], init_vel=[3, 4, 5],
                             init_time=7)
    assert states[0] == pytest.approx([1, 2, -300, 3, 4, 5])
    assert times[0] == 7

def test_core_dynamic_time_goes_with_the_step():
    """Time increases by one step, except for the interpolated last point."""
    _, times = run_core(step=0.1)
    assert np.diff(times[:-1]) == pytest.approx(0.1)
    assert 0 < times[-1] - times[-2] <= 0.1 + 1e-12

def test_core_dynamic_altitude_stays_positive_before_the_end():
    """Only the last point is on the ground."""
    states, _ = run_core(step=0.1)
    assert np.all(states[:-1, 2] < 0)

def test_core_dynamic_initial_time_shifts_the_result():
    """Starting at t = 5 s: same fall, shifted by 5 s."""
    _, times = run_core(init_time=5)
    assert times[0] == 5
    assert times[-1] == pytest.approx(5 + free_fall_time(1000), abs=1e-3)

def test_core_dynamic_ballistic_trajectory():
    """Thrown upwards from 100 m: horizontal speed is constant."""
    w0, u0, h0 = -50.0, 30.0, 100.0
    states, times = run_core(init_pos=[0, 0, -h0], init_vel=[u0, 0, w0])
    t_impact = (-w0 + np.sqrt(w0**2 + 2 * G0 * h0)) / G0
    assert times[-1] == pytest.approx(t_impact, abs=1e-3)
    assert states[-1][0] == pytest.approx(u0 * t_impact, abs=1e-2)
    assert states[-1][3] == pytest.approx(u0)
    assert states[-1][5] == pytest.approx(w0 + G0 * t_impact, abs=1e-2)
    # It first goes up before falling
    assert np.min(states[:, 2]) < -h0

def test_core_dynamic_constant_force():
    """Constant force: constant acceleration (fD/m + g down, fN/m north)."""
    h0, f_north, f_down = 200.0, 4.0, 10.0
    a_down = f_down / M + G0
    states, times = run_core(init_pos=[0, 0, -h0],
                             forces=[f_north, 0, f_down])
    t_impact = free_fall_time(h0, a_down)
    assert times[-1] == pytest.approx(t_impact, abs=1e-3)
    assert states[-1][0] == pytest.approx(
        0.5 * (f_north / M) * t_impact**2, abs=1e-2)

def test_core_dynamic_without_gravity():
    """g0 = 0 is allowed: a downward force alone makes the body fall."""
    h0, f_down = 50.0, 10.0
    _, times = run_core(init_pos=[0, 0, -h0], g0=0, forces=[0, 0, f_down])
    assert times[-1] == pytest.approx(free_fall_time(h0, f_down / M),
                                      abs=1e-3)

def test_core_dynamic_lands_on_a_step_boundary():
    """The body reaches the ground exactly at the end of a step."""
    h0 = 0.5 * G0 * 1.0**2
    states, times = run_core(init_pos=[0, 0, -h0], step=0.5)
    assert states[-1][2] == pytest.approx(0, abs=1e-9)
    assert times[-1] == pytest.approx(1.0, abs=1e-9)

def test_core_dynamic_landing_in_a_single_step():
    """The first step already goes through the ground."""
    states, times = run_core(init_pos=[0, 0, -0.001], step=1)
    assert states.shape == (2, 6)
    assert states[-1][2] == pytest.approx(0, abs=1e-9)
    assert 0 < times[-1] < 1

def test_core_dynamic_convergence_with_the_step():
    """Dividing the step by 10 greatly reduces the error on impact time."""
    t_exact = free_fall_time(1000)
    error_coarse = abs(run_core(step=0.1)[1][-1] - t_exact)
    error_fine = abs(run_core(step=0.01)[1][-1] - t_exact)
    assert error_fine < error_coarse / 50

@pytest.mark.parametrize(("forces", "g0"), [
    ([0, 0, 0], G0),             # gravity only
    ([0, 0, 0], 0),              # nothing at all: kinetic energy constant
    ([4, -3, -10], G0),          # constant force on top of gravity
    ([4, -3, 10], 0),            # constant force alone
], ids=str)
def test_core_dynamic_energy_conservation(forces, g0):
    """Energy is conserved for a constant acceleration a = f/m + g.

    The specific energy E = |v|^2 / 2 - a . r (r = position, a = total
    acceleration vector, down axis included) does not change. The last
    point is left out: it is interpolated, not integrated.
    """
    states, _ = run_core(init_pos=[0, 0, -500], init_vel=[20, -10, 5],
                         forces=forces, g0=g0, step=0.05)
    acceleration = np.array(forces) / M + np.array([0, 0, g0])
    energy = (0.5 * np.sum(states[:-1, 3:]**2, axis=1)
              - states[:-1, :3] @ acceleration)
    assert energy == pytest.approx(energy[0], abs=1e-6)

def test_core_dynamic_no_warning_when_landing():
    """A normal landing does not raise any warning."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        run_core()

def test_core_dynamic_hover_reaches_timeout():
    """Force equal to the weight: it never lands, a warning tells it."""
    with pytest.warns(RuntimeWarning, match="timeout"):
        states, times = run_core(
            init_pos=[0, 0, -100], forces=[0, 0, -M * G0],
            step=0.1, time_max=5)
    assert times[-1] - times[0] == pytest.approx(5, abs=0.1)
    assert states[:, 2] == pytest.approx(-100, abs=1e-6)

def test_core_dynamic_accepts_integers_and_numpy_numbers():
    """Integers and numpy numbers are valid for every numerical argument."""
    states, times = run_core(
        init_pos=[0, 0, -100], init_vel=[1, 0, 0], init_time=0, step=1,
        forces=[0, 0, 0], g0=10, mass=3, time_max=np.int64(100))
    assert states[-1][2] == pytest.approx(0, abs=1e-9)
    states, times = run_core(step=np.float64(0.1), mass=np.float64(2.0),
                             g0=np.float64(G0))
    assert times[-1] == pytest.approx(free_fall_time(1000), abs=1e-3)

def test_core_dynamic_input_untouched():
    """The lists given by the user are not modified."""
    init_pos, init_vel, forces = [0, 0, -100], [1, 2, 3], [4, 5, 6]
    run_core(init_pos=init_pos, init_vel=init_vel, forces=forces)
    assert init_pos == [0, 0, -100]
    assert init_vel == [1, 2, 3]
    assert forces == [4, 5, 6]

@pytest.mark.parametrize(("overrides"), [
    {"init_pos": (0, 0, -100)},
    {"init_vel": np.zeros(3)},
    {"forces": "abc"},
    {"init_pos": 5},
    {"init_pos": [0, 0, "a"]},
    {"init_vel": [0, None, 0]},
    {"forces": [0, 0, True]},
    {"step": "0.1"},
    {"mass": None},
    {"g0": "9.8"},
    {"time_max": [10]},
    {"init_time": True},
], ids=str)
def test_core_dynamic_wrong_type(overrides):
    """Wrong types are refused with a TypeError."""
    with pytest.raises(TypeError, match="type is incorrect"):
        run_core(**overrides)

@pytest.mark.parametrize(("overrides"), [
    {"init_pos": [0, 0]},
    {"init_vel": [0, 0, 0, 0]},
    {"forces": []},
], ids=str)
def test_core_dynamic_wrong_length(overrides):
    """Lists that are not of length 3 are refused with a ValueError."""
    with pytest.raises(ValueError, match="correct length"):
        run_core(**overrides)

@pytest.mark.parametrize(("overrides"), [
    {"step": 0},
    {"step": -0.1},
    {"mass": 0},
    {"mass": -1},
    {"time_max": 0},
    {"time_max": -5},
    {"init_pos": [0, 0, 0]},
    {"init_pos": [0, 0, 5]},
], ids=str)
def test_core_dynamic_not_strictly_positive(overrides):
    """Step, mass, time_max and altitude must be strictly positive."""
    with pytest.raises(ValueError, match="greater than zero"):
        run_core(**overrides)

@pytest.mark.parametrize(("overrides", "message"), [
    ({"g0": -1}, "Gravitation"),
    ({"init_time": -1}, "Time"),
], ids=str)
def test_core_dynamic_negative_values(overrides, message):
    """A negative gravitation or initial time is refused."""
    with pytest.raises(ValueError, match=message):
        run_core(**overrides)

# =========================
#          OUTPUTS
# =========================

def state_from_angles(V, chi, gamma):
    """State at the origin, with the velocity given by Zipfel's eq. 3.25."""
    return np.array([
        0.0, 0.0, 0.0,
        V * np.cos(gamma) * np.cos(chi),
        V * np.cos(gamma) * np.sin(chi),
        -V * np.sin(gamma),
    ])

@pytest.mark.parametrize(("velocity", "expected"), [
    ([3, 4, 0], (5, np.arctan2(4, 3), 0)),
    ([1, 0, 0], (1, 0, 0)),
    ([0, 1, 0], (1, np.pi / 2, 0)),
    ([-1, 0, 0], (1, np.pi, 0)),
    ([0, -1, 0], (1, -np.pi / 2, 0)),
    ([1, 0, 1], (np.sqrt(2), 0, -np.pi / 4)),    # going down
    ([1, 0, -1], (np.sqrt(2), 0, np.pi / 4)),    # going up
    ([0, 0, 5], (5, 0, -np.pi / 2)),             # vertical fall
    ([0, 0, 0], (0, 0, 0)),
])
def test_outputs_known_values(velocity, expected):
    """V, xi and gamma are the ones computed by hand."""
    state = np.array([0.0, 0.0, 0.0] + velocity, dtype=float)
    V, xi, gamma, _ = core.outputs(state)
    assert pytest.approx(expected[0]) == V
    assert xi == pytest.approx(expected[1], abs=1e-12)
    assert gamma == pytest.approx(expected[2], abs=1e-12)

@pytest.mark.parametrize("z", [-1000.0, -1.5, 0.0, 20.0])
def test_outputs_altitude(z):
    """The altitude is minus the down component of the position."""
    state = np.array([5.0, 6.0, z, 1.0, 2.0, 3.0])
    assert core.outputs(state)[3] == pytest.approx(-z)

@pytest.mark.parametrize(("V", "chi", "gamma"), VELOCITY_ANGLES)
def test_outputs_round_trip_with_initialisation(V, chi, gamma):
    """Initialising the velocity from (V, chi, gamma) and reading it back."""
    V_out, xi_out, gamma_out, _ = core.outputs(
        state_from_angles(V, chi, gamma))
    assert V_out == pytest.approx(V)
    assert gamma_out == pytest.approx(gamma)
    if abs(gamma) < np.pi / 2:      # chi is undefined for a vertical flight
        assert xi_out == pytest.approx(chi)

def test_outputs_one_state_gives_scalars():
    """A single state vector gives one value for each output."""
    for output in core.outputs(np.array([0, 0, -10, 1, 2, 3.0])):
        assert np.ndim(output) == 0

def test_outputs_history_shapes():
    """A history of N state vectors gives N values for each output."""
    states = np.array([state_from_angles(*angles)
                       for angles in VELOCITY_ANGLES])
    outputs = core.outputs(states)
    assert len(outputs) == 4
    for output in outputs:
        assert isinstance(output, np.ndarray)
        assert output.shape == (len(VELOCITY_ANGLES),)

def test_outputs_history_matches_single_states():
    """Computing the whole history or state by state is the same."""
    states = np.array([state_from_angles(*angles)
                       for angles in VELOCITY_ANGLES])
    whole = core.outputs(states)
    for index, state in enumerate(states):
        for column, single in zip(whole, core.outputs(state), strict=False):
            assert column[index] == pytest.approx(single)

def test_outputs_accepts_a_list():
    """A list of numbers is converted, the result is the same."""
    values = [0, 0, -10, 3, 4, 0]
    assert core.outputs(values) == pytest.approx(
        core.outputs(np.array(values, dtype=float)))

def test_outputs_input_untouched():
    """The state vectors given are not modified."""
    states = np.array([[0, 0, -10, 1, 2, 3.0], [0, 0, -5, 1, 2, 4.0]])
    copy = states.copy()
    core.outputs(states)
    assert np.array_equal(states, copy)

@pytest.mark.parametrize("shape", [(5,), (3, 7), (4, 5), (1,)])
def test_outputs_wrong_last_axis(shape):
    """Anything that does not end with 6 components is refused."""
    with pytest.raises(ValueError, match="length 6"):
        core.outputs(np.zeros(shape))

def test_outputs_after_core_dynamic():
    """At impact of a free fall: altitude 0, V = g t, going straight down."""
    states, times = run_core()
    V, _, gamma, altitude = core.outputs(states)
    assert altitude[0] == pytest.approx(1000)
    assert altitude[-1] == pytest.approx(0, abs=1e-9)
    assert V[-1] == pytest.approx(G0 * times[-1], abs=1e-2)
    assert gamma[-1] == pytest.approx(-np.pi / 2)
    assert np.all(np.diff(altitude) < 0)
