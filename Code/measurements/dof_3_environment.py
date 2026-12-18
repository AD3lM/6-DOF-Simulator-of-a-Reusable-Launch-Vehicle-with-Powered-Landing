#!/usr/bin/env python3
"""Measurements for 3-dof environment functions

Author: Adrien Delmas
Date: 18/12/2026
Description: Measurements tests to have data on time of execution, 
             precision etc. Helpful to get a hand on the outputs of the 
             functions of the simulation one by one. All of the data 
             measured of my implementation comes from here.
"""

# Library
import time

import matplotlib.pyplot as plt
import numpy as np

import dof_3.environment as env

# ----------------------------------------------------------------------
#                  GRID N2 NUMBER DENSITY MEASUREMENTS
# ----------------------------------------------------------------------
# The measurements below is made for the grid_number_density_N2 
# function.
# 
# See below the measurements descriptions :
#   
#   * TODO
#
# ----------------------------------------------------------------------

# --- Functions ---

def TIMER_grid_number_density_N2(
        lower_bound: int | float | np.number,
        upper_bound: int | float | np.number,
        step: int | float | np.number) -> tuple[np.ndarray, float]:
    """Timing the function for a set of variables."""
    start = time.time()
    grid = env.grid_number_density_N2(lower_bound, upper_bound, step)
    end = time.time()
    chrono = end - start
    return grid, chrono

def VARIATION_grid_number_density_N2(grid: np.ndarray) -> list:
    """Computes the variation from one number density to the next."""
    previous_number_density = grid[0][1]
    variations = []
    for row in grid:
        height = row[0]
        number_density = row[1]
        variations.append(
                            [
                                height, 
                                abs(previous_number_density - number_density) \
                                / number_density
                            ]
                        )
        previous_number_density = number_density
    return variations

def FIGURES_grid_number_density_N2(
        grid: np.ndarray,
        variations: list,
        chrono: float,
        step: int | float | np.number) -> None:
    """Plot the N2 number density and its variation versus the height.

    Two figures are created, with blue crosses that are not linked.

    Args:
        grid: Rows of [height in m, number density in m^-3].
        variations: Rows of [height in m, variation of the number density].
        chrono: Execution time of the grid computation, in seconds.
        step: Step of the grid, in meters.
    """
    info = f"step = {step} m, time = {chrono:.2f} s"

    heights = np.array(grid)[:, 0]
    densities = np.array(grid)[:, 1]
    variation_heights = np.array(variations)[:, 0]
    variation_values = np.array(variations)[:, 1]

    # Figure 1: number density
    plt.figure()
    plt.plot(heights, densities, linestyle="none", marker="x", color="blue")
    plt.yscale("log")
    plt.xlabel("Altitude Z (m)")
    plt.ylabel("N2 number density (m$^{-3}$)")
    plt.title(f"N2 number density versus altitude\n{info}")
    plt.grid(True)

    # Figure 2: variation between two consecutive number densities
    plt.figure()
    plt.plot(variation_heights, variation_values,
             linestyle="none", marker="x", color="blue")
    plt.yscale("log")
    plt.xlabel("Altitude Z (m)")
    plt.ylabel("Variation of the N2 number density (m$^{-3}$)")
    plt.title(f"N2 number density variation versus altitude\n{info}")
    plt.grid(True)

    plt.show()

# --- Testing values ---
testing_values = [
#   [lower_bound, upper_bound, step]
    [86000, 1000000, 10]
]

# --- Tests ---

grid, chrono = TIMER_grid_number_density_N2(
            testing_values[0][0], 
            testing_values[0][1], 
            testing_values[0][2]
        )
variations = VARIATION_grid_number_density_N2(grid)

FIGURES_grid_number_density_N2(
    grid, variations, chrono, testing_values[0][2])