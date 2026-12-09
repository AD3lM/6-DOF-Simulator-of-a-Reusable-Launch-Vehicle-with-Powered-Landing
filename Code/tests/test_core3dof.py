#!/usr/bin/env python3
"""Core dynamics for a 3-DOF simulation testing.

Author: Adrien Delmas
Date: 09/12/2026
Description: Testing the implmentation of the 3-DOF simulation.
"""

# Libraries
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

# =========================
#    NEWTONIAN EQUATIONS
# =========================

@pytest.mark.parametrize(("state", "forces", "g", "m", "expected"), VALID_CASES)
def test_newtonian_equations_values(state, forces, g, m, expected):
    """The derivative matches the hand-computed one."""
    result = core.newtonian_equations(0.0, np.array(state, dtype=float),
                                      forces, g, m)
    assert result == pytest.approx(expected)

@pytest.mark.parametrize(("state", "forces", "g", "m", "expected"), VALID_CASES)
def test_newtonian_equations_output_format(state, forces, g, m, expected):
    """The output is a float ndarray of 6 components (what RK4 needs)."""
    result = core.newtonian_equations(0.0, np.array(state, dtype=float),
                                      forces, g, m)
    assert isinstance(result, np.ndarray)
    assert result.shape == (6,)
    assert result.dtype == np.float64

@pytest.mark.parametrize(("state", "forces", "g", "m", "expected"), VALID_CASES)
def test_newtonian_equations_input_untouched(state, forces, g, m, expected):
    """The state and the forces given are not modified."""
    y = np.array(state, dtype=float)
    y_copy = y.copy()
    forces_copy = list(forces)
    core.newtonian_equations(0.0, y, forces, g, m)
    assert np.array_equal(y, y_copy)
    assert forces == forces_copy

@pytest.mark.parametrize("t", [0, 1, 123.4, -5])
def test_newtonian_equations_independent_of_time(t):
    """The model is autonomous: t does not change the result."""
    state, forces, g, m, expected = CASE_CONSTANT_FORCE
    result = core.newtonian_equations(t, np.array(state, dtype=float),
                                      forces, g, m)
    assert result == pytest.approx(expected)

@pytest.mark.parametrize("position", [[0, 0, 0], [1e3, -2e3, -5e4]])
def test_newtonian_equations_independent_of_position(position):
    """Flat Earth with constant g: the acceleration ignores the position."""
    state = np.array(position + [1.0, 2.0, 3.0])
    result = core.newtonian_equations(0.0, state, [1, 2, 3], G0, M)
    assert result[3:] == pytest.approx([0.5, 1.0, 1.5 + G0])

def test_newtonian_equations_works_with_ndarray_forces():
    """Forces given as an ndarray give the same result as a list."""
    state, forces, g, m, expected = CASE_CONSTANT_FORCE
    result = core.newtonian_equations(0.0, np.array(state, dtype=float),
                                      np.array(forces, dtype=float), g, m)
    assert result == pytest.approx(expected)

def test_newtonian_equations_with_solver():
    """Integration check: hover stays put, free fall follows h0 - g t^2 / 2."""
    t_end, h = 2.0, 0.1
    free_fall = rk4.solver(
        int(round(t_end / h)), np.array([0, 0, -1000.0, 0, 0, 0]), h,
        lambda t, y: core.newtonian_equations(t, y, [0, 0, 0], G0, M), 0.0)
    assert free_fall[-1][2] == pytest.approx(-1000 + 0.5 * G0 * t_end**2)
    assert free_fall[-1][5] == pytest.approx(G0 * t_end)
