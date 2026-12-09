#!/usr/bin/env python3
"""Core dynamics of the 3-DOF simulation.

Author: Adrien Delmas
Date: 09/12/2026
Description: Implements the equations handling the core dynamic of the
             3-DOF simulation. All of the hypothesis made are resumed in
             the FRAMING.md document.
"""

# Library
import numpy as np


def newtonian_equations(
        t: int | float | np.number,
        y: np.ndarray,
        forces: list, g: float, m: int | float | np.number
        ) -> np.ndarray:
    """Equations coming from Newton's second law.

    Y = [x, y, z, u, v, w].
    dx/dt = u, dy*/dt = v, dz/dt = w,
    du/dt = fN/m, dv/dt = fE/m, dw/dt = fD/m + g.
    """
    # Extracting forces
    fN = forces[0]
    fE = forces[1]
    fD = forces[2]

    return np.array(
        [y[3], y[4], y[5], # dx/dt, dy/dt, dz/dt
        fN/m, fE/m, fD/m + g] # du/dt, dv/dt, dw/dt
    )

"""
def giveaname(
    s0: list, v0: list,
    step: int,
    forces: list, g: float | np.number,
    m: float | int | np.number
    ):
    """"""
    result = [0, 0, 0, 0, 0, 0]

    h = -s0[2]

    # TODO: include the checkings here before looping, one time

    # Initial conditions
    u_0 = v0[0]
    v_0 = v0[1]
    w_0 = v0[2]

    x_0 = s0[0]
    y_0 = s0[1]
    z_0 = s0[2]

    # Forces
    fN = forces[0]
    fE = forces[1]
    fD = forces[2]

    while h > 0:
        # differential equation for the velocity
        u = rk4.solver(1, u_0, step, fN, ?)
        v = rk4.solver(1, v_0, step, fE, ?)
        w = rk4.solver(1, w_0, step, fD + g, ?)

        # differential equation for the position
        x = rk4.solver(1, x_0, step, u, ?)
        y = rk4.solver(1, y_0, step, v, ?)
        z = rk4.solver(1, z_0, step, w, ?)

        h = -z
"""
