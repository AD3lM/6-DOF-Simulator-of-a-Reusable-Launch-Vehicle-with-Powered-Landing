#!/usr/bin/env python3
"""Differential equation solver.

Author: Adrien Delmas
Date: 07/12/2026
Description: Solving a differential equation using the Fourth-Order
             Runge-Kutta (RK4). Explanations can be found on the
             Wikipedia page :
             https://en.wikipedia.org/wiki/Runge%E2%80%93Kutta_methods
"""

# Library
import inspect
from collections.abc import Callable

import numpy as np

# =================================
#         CHECKING FUNCTIONS
# =================================

def _check_slopes(
    function: Callable,
    t_n: int | float | np.number,
    y_n: int | float | np.number | np.ndarray
    ) -> None:
    """Cheking Type and Attribute errors for slopes of the K4 method."""
    valid_types_tn = (int, float, np.number)
    valid_types_yn = (int, float, np.number, np.ndarray)

    # Checking if this is a function
    if not callable(function):
        raise TypeError("This is not a function")

    # Checking if this is the right arguments type
    if not isinstance(t_n, valid_types_tn) \
    or not isinstance(y_n, valid_types_yn):
        raise TypeError("Arguments y_n and/or t_n are of invalid type")

    # Checking if the function needs exactly two arguments
    if len(inspect.signature(function).parameters) != 2:
        raise AttributeError("The function doesn't need exactly"
                                " two parameters")

def _check_step(h: int | float | np.number) -> None:
    """Check that step is strictly positive and of the right type."""
    # Checking type
    if not isinstance(h, (int, float, np.number)):
        raise TypeError("The step is not of right type")

    # Checking positivity
    if h <= 0:
        raise ValueError("The step must be strictly positive")

# =================================
#           K4 FUNCTIONS
# =================================

def _k1(
    function: Callable,
    t_n: int | float | np.number,
    y_n: int | float | np.number | np.ndarray
    ) -> int | float | np.number | np.ndarray:
    """k1 slope of the RK4 method.

    Compute the first slope of the K4 method define by this equation:
    k1 = f(tn, yn)
    """
    # Checkings
    _check_slopes(function, t_n, y_n)
    return function(t_n, y_n)

def _k2(
    function: Callable,
    t_n: int | float | np.number,
    y_n: int | float | np.number | np.ndarray,
    k1: int | float | np.number | np.ndarray,
    h:  int | float | np.number,
    ) -> int | float | np.number | np.ndarray:
    """k2 slope of the RK4 method.

    Compute the second slope of the K4 method define by this equation:
    k2 = f(tn + h/2, yn + (h/2)*k1)
    """
    # Checkings
    _check_slopes(function, t_n, y_n)
    _check_step(h)
    return function(t_n + h/2, y_n + (h/2) * k1)

def _k3(
    function: Callable,
    t_n: int | float | np.number,
    y_n: int | float | np.number | np.ndarray,
    k2: int | float | np.number | np.ndarray,
    h:  int | float | np.number,
    ) -> int | float | np.number | np.ndarray:
    """k3 slope of the RK4 method.

    Compute the third slope of the K4 method define by this equation:
    k3 = f(tn + h/2, yn + (h/2)*k2)
    """
    # Checkings
    _check_slopes(function, t_n, y_n)
    _check_step(h)
    return function(t_n + h/2, y_n + (h/2) * k2)

def _k4(
    function: Callable,
    t_n: int | float | np.number,
    y_n: int | float | np.number | np.ndarray,
    k3: int | float | np.number | np.ndarray,
    h:  int | float | np.number,
    ) -> int | float | np.number | np.ndarray:
    """k4 slope of the RK4 method.

    Compute the fourth slope of the K4 method define by this equation:
    k4 = f(tn + h, yn + h*k3)
    """
    # Checkings
    _check_slopes(function, t_n, y_n)
    _check_step(h)
    return function(t_n + h, y_n + h * k3)

def _yn1(
    y_n: int | float | np.number | np.ndarray,
    h:  int | float | np.number,
    f : Callable,
    t_n: int | float | np.number,
    ) -> int | float | np.number | np.ndarray:
    """Compute y at step n+1.

    The RK4 method gives us:
    y_{n+1} = y_n + h/6 * (k1 + 2*k2 + 2*k3 + k4)
    """
    # Slopes
    k_1 = _k1(f, t_n, y_n)
    k_2 = _k2(f, t_n, y_n, k_1, h)
    k_3 = _k3(f, t_n, y_n, k_2, h)
    k_4 = _k4(f, t_n, y_n, k_3, h)

    return y_n + h/6 * (k_1 + 2*k_2 + 2*k_3 + k_4)

def solver(
    n: int,
    y_n: int | float | np.number | np.ndarray,
    h:  int | float | np.number,
    f : Callable,
    t_n: int | float | np.number,
    ) -> int | float | np.number | np.ndarray:
    """Solve differential equations with the RK4 method.

    Made for Cauchy's problem:
    f(t, y) = y', y(t0) = y0

    n is the number of point at which to evaluate the solution,
    and h is the step, so for 6 points with a step of 0.2 the solution
    will be evaluated at [0, 0.2, 0.4, 0.6, 0.8, 1].
    """
    results = [y_n]

    # Checking n
    if not isinstance(n, int) or isinstance(n, bool):
        raise TypeError("n must be an integer")
    if n < 1 :
        raise ValueError("n must be greater or equal to 1")

    # Solving for each step
    for _index in range(n):
        y_n1 = _yn1(y_n, h, f, t_n)
        results.append(y_n1)

        # Updating parameters
        y_n = y_n1
        t_n = t_n + h

    return results
