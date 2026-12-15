#!/usr/bin/env python3
"""Core dynamics of the 3-DOF simulation.

Author: Adrien Delmas
Date: 09/12/2026
Description: Implements the equations handling the core dynamic of the
             3-DOF simulation. All of the hypothesis made are resumed in
             the FRAMING.md document.
"""

# Library
from warnings import warn

import numpy as np

import tools.diff_eq_solv as rk4

# =================================
#         CHECKING FUNCTIONS
# =================================

def _checking_len_list(lists: list, length: int):
    """Check the length of a list."""
    for element_list in lists:
        if len(element_list) != length:
            raise ValueError(f"The list {element_list} is not of correct"
                             f" length. Expected : {length}. "
                             f"Received : {len(element_list)}")

def _checking_shape_ndarray(ndarray: np.ndarray, tuple_shape: tuple):
    """Check the shape of a ndarray."""
    if np.shape(ndarray) != tuple_shape:
        raise ValueError("The ndarray is not of correct shape."
                         f" Expected : {tuple_shape}. "
                         f"Received : {np.shape(ndarray)}")

def _checking_type(elements: list, tuple_type: tuple):
    """Check the type."""
    for element in elements:
        if bool not in tuple_type and isinstance(element, bool):
            raise TypeError(f"The type is incorrect. "
                            f"Expected : {tuple_type}. "
                            f"Received : {type(element)}")
        if not isinstance(element, tuple_type):
            raise TypeError(f"The type is incorrect. "
                            f"Expected : {tuple_type}. "
                            f"Received : {type(element)}")

def _checking_type_of_lists(lists: list, tuple_type: tuple):
    """Check the type of elements of lists."""
    for element in lists:
        _checking_type(element, tuple_type)

def _checking_strict_positivity(elements: list):
    """Check the positivity of the element."""
    for element in elements:
        if element <= 0:
            raise ValueError(f'The element : "{element}" should be'
                             ' greater than zero')

# =================================
#           CORE FUNCTIONS
# =================================

def _newtonian_equations(
        time: int | float | np.number,
        state_vector: np.ndarray,
        forces: list, g: float, mass: int | float | np.number
        ) -> np.ndarray:
    """Equations coming from Newton's second law.

    State vector = [x, y, z, u, v, w].
    dx/dt = u, dy*/dt = v, dz/dt = w,
    du/dt = fN/m, dv/dt = fE/m, dw/dt = fD/m + g.

    Args:
        time: Not used here but needed for the solving.
        state_vector: Info in the description.
        forces: Forces exerced on the body along the three axis.
        g: Gravitational field strengh.
        mass: Self-explanatory.

    Returns:
        Equations of motion.

    """
    # Extracting forces
    fN = forces[0]
    fE = forces[1]
    fD = forces[2]

    return np.array(
        # dx/dt, dy/dt, dz/dt
        # du/dt, dv/dt, dw/dt
        [state_vector[3], state_vector[4], state_vector[5],
        fN/mass, fE/mass, fD/mass + g]
    )

def _linear_interpolation(
    state_vector_results: np.ndarray,
    time_results: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
    """Linear interpolation between two points.

    Takes the two last elements for each and compute the interpolation
    for the point where the altitude is equal to zero.

    Args:
        state_vector_results: Each element is composed of the position
                              and the velocity of the body:
                              [x, y, z, u, v, w].
        time_results        : Time associated with each state vector.

    Returns:
        The two copies of the arrays with their last element 
        replaced by the interpolation.

    """
    # Copies
    state_vector_results_copy = np.copy(state_vector_results)
    time_results_copy = np.copy(time_results)

    # Slope of the line used to interpolate
    eta = (0 - state_vector_results_copy[-1][2]) / \
          (state_vector_results_copy[-2][2] - \
           state_vector_results_copy[-1][2])

    state_vector_results_0_altitude = (
        state_vector_results_copy[-2] - state_vector_results_copy[-1]
        ) * eta + state_vector_results_copy[-1]
    state_vector_results_copy[-1] = state_vector_results_0_altitude

    time_results_0 = (time_results_copy[-2] - time_results_copy[-1]) \
                     * eta + time_results_copy[-1]
    time_results_copy[-1] = time_results_0

    return state_vector_results_copy, time_results_copy

def core_dynamic(
    init_pos: list, init_vel: list, init_time: int | float | np.number,
    step: int | float | np.number,
    forces: list, g0: int | float | np.number,
    mass: int | float | np.number,
    time_max: int | float | np.number
    ) -> tuple[np.ndarray, np.ndarray]:
    """Solve the core dynamic equations of the 3-DOF model.

    There are six differential equations coming from Newton's second
    law. They are simultaneously solved by the RK4 method step by step.

    Args:
        init_pos:  Initial x, y, z position of the body.
        init_vel:  Initial u, v, w velocity of the body.
        init_time: Initial time at which start the simulation.
        step:      Increment the time at which we solve the equations.
        forces:    Forces applied to the body on the three axis.
        g0:        Gravitational field strengh.
        mass:      The mass of the body.
        time_max:  Maximum time allowed for the computation.

    Returns:
        The ndarray of computed state vector at each step and the
        ndarray containing the time corresponding.

    Raises:
        ValueError: If any of the following occur:
            * The starting altitude is lesser or equal to zero.
            * The list is not of expected length.
            * The element is not stricly positive as intended.
            * Gravitation is strictly negative.
            * Time is strictly negative.
        TypeError: The type is not the one expected.

    Warns:
        RuntimeWarning: Computation reached timeout.

    """
    # Checking the type of arguments
    _checking_type([init_pos, init_vel, forces], (list,))
    _checking_type([init_time, g0, mass, time_max, step],
                    (int, float, np.number))

    # Checking the length
    _checking_len_list([init_pos, init_vel, forces], 3)

    # Checking the type of elements of list arguments
    _checking_type_of_lists([init_pos, init_vel, forces],
                            (int, float, np.number))

    # Checking the values
    _checking_strict_positivity([mass, step,
                                 time_max, -init_pos[2]])
    if g0 < 0:
        raise ValueError("Gravitation can't be negative")
    if init_time < 0:
        raise ValueError("Time can't be negative")

    # Initial conditions
    state_vector_n = np.concatenate((init_pos, init_vel), dtype=float)
    time_n = init_time
    altitude = -init_pos[2]
    state_vector_results = [state_vector_n]
    time_results = [time_n]

    # Problem to be solved by RK4, formatting to fit the solver
    def cauchy_problem(t, y):
        return _newtonian_equations(t, y, forces, g0, mass)

    # Solving loop
    while altitude > 0 and (time_n - init_time) < time_max:
        solver_result = rk4.solver(
                n=1, y_n=state_vector_n, h=step,
                f=cauchy_problem,
                t_n=time_n
            )

        # Updating parameters for the next solver iteration
        state_vector_n = solver_result[-1]
        time_n = time_n + step
        altitude = -state_vector_n[2]

        # Historic
        state_vector_results.append(state_vector_n)
        time_results.append(time_n)

    # Converting to np.ndarray
    state_vector_results = np.array(state_vector_results)
    time_results = np.array(time_results, dtype=float)

    # It either stop because of a negative altitude or a timeout
    if altitude <= 0:
        state_vector_results, time_results = _linear_interpolation(
                                                state_vector_results,
                                                time_results
                                                )
    else:
        warn("3-DOF core dynamic computation reached timeout.",
             RuntimeWarning, stacklevel=2)

    return state_vector_results, time_results

def outputs(state_vectors: np.ndarray) -> tuple[np.ndarray, ...]:
    """Compute outputs of the 3-DOF core dynamics from the state vectors.

    state_vectors can be one state vector, shape (6,), or a history,
    shape (N, 6). The ellipsis in [..., 3] means "last axis", so the
    same code handles both cases.

    Args:
        state_vectors: self-explanatory.

    Returns:
        The velocity, the top north velocity angle in the horizontal
        plan, the velocity angle with the horizontal plan, and the
        altitude.

    """
    state_vectors = np.asarray(state_vectors, dtype=float)
    if state_vectors.shape[-1] != 6:
        raise ValueError("The last axis should be of length 6")

    # Initialization
    u = state_vectors[..., 3]
    v = state_vectors[..., 4]
    w = state_vectors[..., 5]
    horizontal_speed = np.hypot(u, v)

    # Computing output with the state vectors
    V = np.hypot(horizontal_speed, w)
    xi = np.atan2(v, u)
    gamma = np.atan2(-w, horizontal_speed)
    altitude = -state_vectors[..., 2]

    return V, xi, gamma, altitude
