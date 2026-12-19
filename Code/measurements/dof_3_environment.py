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
import dof_3.constants as env_const

# ----------------------------------------------------------------------
#                  GRID N2 NUMBER DENSITY MEASUREMENTS
# ----------------------------------------------------------------------
# The measurements below is made for the grid_number_density_N2 
# function.
# 
# See below the measurements descriptions :
#   
#   * TIMER : Time the execution of the grid N2 number density.
#   * VARIATION : Variation between two N2 number density relatively to the 
#                 previous one.
#   * FIGURES : Print the figures for the variations.
#
# ----------------------------------------------------------------------



# --- Measuring Functions ---

def TIMER_grid_number_density_N2(
        heights: np.ndarray
        ) -> tuple[np.ndarray, float]:
    """Timing the function for a set of variables."""
    start = time.perf_counter()
    grid = env.grid_number_density_N2(heights)
    end = time.perf_counter()
    chrono = end - start
    return grid, chrono

def VARIATION_grid_number_density_N2(grid: np.ndarray) -> list:
    """Computes the variation from one number density to the previous one, 
    relatively to the current one."""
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
        name: str,
        grid: np.ndarray,
        variations: list,
        chrono: float) -> None:
    """Plot the N2 number density and its variation versus the height.

    Two figures are created, with blue crosses that are not linked.

    Args:
        name: Name of the grid method used.
        grid: Rows of [height in m, number density in m^-3].
        variations: Rows of [height in m, variation of the number density].
        chrono: Execution time of the grid computation, in seconds.
    """
    info = f"step = {name}, time = {chrono:.2f} s"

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
    plt.title(f"N2 number density versus altitude | {info}\n")
    plt.grid(True)

    # Figure 2: variation between two consecutive number densities
    plt.figure()
    plt.plot(variation_heights, variation_values,
             linestyle="none", marker="x", color="blue")
    plt.yscale("log")
    plt.xlabel("Altitude Z (m)")
    plt.ylabel("Variation of the N2 number density")
    plt.title(f"N2 number density variation versus altitude | {info}\n")
    plt.grid(True)

def FIGURES_comparison_grid_number_density_N2(
        names: list,
        variations: list,
        chronos: list) -> None:
    """Plot on a single figure the variations of every tested grid.

    Each grid has its own color; the points are crosses that are not
    linked. The first row of each variation list is skipped: it is the
    first number density compared with itself, so it is always 0.

    Args:
        names: Name of each grid method used.
        variations: For each grid, rows of [height in m, variation of the
            number density].
        chronos: Execution time of each grid computation, in seconds.
    """
    colors = ["blue", "red", "green", "orange", "purple", "brown"]

    plt.figure()
    for index, name in enumerate(names):
        rows = np.array(variations[index])[1:]
        plt.plot(rows[:, 0], rows[:, 1],
                 linestyle="none", marker="x",
                 color=colors[index % len(colors)],
                 label=f"{name} ({len(rows) + 1} points, "
                       f"{chronos[index]:.2f} s)")
    plt.yscale("log")
    plt.xlabel("Altitude Z (m)")
    plt.ylabel("Variation of the N2 number density")
    plt.title("Comparison of the grids: relative variation versus altitude")
    plt.grid(True)
    plt.legend()

    plt.show()

# --- Testing values ---

def TESTVALUES1_simple_grid(nb_heights: int, precision: int) -> np.ndarray:
    """Creates a simple, evenly spaced grid."""
    return np.linspace(
        env_const.table_5[0][0], 
        env_const.table_5[5][0], 
        nb_heights)

def TESTVALUES2_optimized_grid(
        nb_heights: int, 
        precision: int
        ) -> np.ndarray:
    """Creates the optimal grid to minimize relative variation of number 
    density.

    For details, look the demonstration in the related section of the 
    report paper.
    
    Args:
        nb_heights: Number of heights at which to ealuate number density.
        precision: Number of points used to make the L(Z) grid.
    
    Returns:
        The optimal grid.
    """
    # Computing L for the specified number of points
    heights = np.linspace(
        env_const.table_5[0][0], 
        env_const.table_5[5][0], 
        precision)
    n_grid = env.grid_number_density_N2(heights)
    L_grid = np.log(n_grid[:, 1])

    # creating evenly spaced ln(number density) from Z = 86km to Z = 1000km
    equal_ln_levels = np.linspace(L_grid[0], L_grid[-1], nb_heights)

    # Interpolation
    Z_grid = np.interp(-equal_ln_levels, -L_grid, heights)
    Z_grid[0], Z_grid[-1] = 86000, 1000000

    return Z_grid

TESTING_VALUES = {
    "Evenly spaced grid": TESTVALUES1_simple_grid,
    "Optimize spaced grid": TESTVALUES2_optimized_grid
}

# --- Tests ---

def TESTS_grid_number_density_N2(
        nb_heights: int, 
        precision: int
        ):
    """Tests every testing values."""
    # Initialization
    chronos = []
    variations = []
    for name, test in TESTING_VALUES.items():
        # Timing
        grid, chrono = TIMER_grid_number_density_N2(
            test(nb_heights, precision)
            )
        chronos.append(chrono)

        # Variations
        variation = VARIATION_grid_number_density_N2(grid)
        variations.append(variation)

        # Figures
        FIGURES_grid_number_density_N2(name, grid, variation, chrono)

    # Results
    names = list(TESTING_VALUES)
    criteria = {
        "sum": np.sum,
        "mean": np.mean,
        "max": np.max,
        "std": np.std
        }
    # The first row is skipped: it is compared with itself, so it is 0.
    values = [np.array(variation)[1:, 1] for variation in variations]
    results = {
        criterion: [function(value) for value in values]
        for criterion, function in criteria.items()
        }

    print(f"\n{nb_heights} heights, precision {precision}")
    print(f"{'grid':<24}"
          + "".join(f"{criterion:>12}" for criterion in criteria)
          + f"{'time (s)':>12}")
    for index, name in enumerate(names):
        print(f"{name:<24}"
              + "".join(f"{results[criterion][index]:>12.4g}"
                        for criterion in criteria)
              + f"{chronos[index]:>12.2f}")
    print("\nThe lowest value is the best:")
    for criterion in criteria:
        best = int(np.argmin(results[criterion]))
        print(f"  {criterion:<6}: {names[best]} "
              f"({results[criterion][best]:.4g})")

    # Comparative figures
    FIGURES_comparison_grid_number_density_N2(names, variations, chronos)

# --- Execution ---

TESTS_grid_number_density_N2(1000, 10000)