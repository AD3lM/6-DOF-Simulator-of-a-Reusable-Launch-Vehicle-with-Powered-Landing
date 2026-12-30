#!/usr/bin/env python3
"""Measurements for 3-dof environment functions.

Author: Adrien Delmas
Date: 18/12/2026
Description: Measurements tests to have data on time of execution,
             precision etc. Helpful to get a hand on the outputs of the
             functions of the simulation one by one. All of the data
             measured of my implementation comes from here.
"""

# Library
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import dof_3.constants as env_const
import dof_3.environment as env

# ----------------------------------------------------------------------
#             GRID N2 NUMBER DENSITY MEASUREMENTS - VARIATIONS
# ----------------------------------------------------------------------
# The measurements below is made for the grid_number_density
# function, and is optimized for the variations.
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

def TIMER_grid_number_density(
        heights: np.ndarray
        ) -> tuple[np.ndarray, float]:
    """Time the function for a set of variables."""
    start = time.perf_counter()
    grid = env.grid_number_density(heights, "N2")
    end = time.perf_counter()
    chrono = end - start
    return grid, chrono

def VARIATION_grid_number_density(grid: np.ndarray) -> list:
    """Compute the variation from one number density to the previous one."""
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

def FIGURES_grid_number_density(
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

def FIGURES_comparison_grid_number_density(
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
    """Create a simple, evenly spaced grid."""
    return np.linspace(
        env_const.table_5[0][0],
        env_const.table_5[5][0],
        nb_heights)

def TESTVALUES2_optimized_grid(
        nb_heights: int,
        precision: int
        ) -> np.ndarray:
    """Create the optimal grid to minimize relative number density variation.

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
    n_grid = env.grid_number_density(heights, "N2")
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

def TESTS_grid_number_density(
        nb_heights: int,
        precision: int
        ):
    """Test every testing values."""
    # Initialization
    chronos = []
    variations = []
    for name, test in TESTING_VALUES.items():
        # Timing
        grid, chrono = TIMER_grid_number_density(
            test(nb_heights, precision)
            )
        chronos.append(chrono)

        # Variations
        variation = VARIATION_grid_number_density(grid)
        variations.append(variation)

        # Figures
        FIGURES_grid_number_density(name, grid, variation, chrono)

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
    FIGURES_comparison_grid_number_density(names, variations, chronos)

# --- Execution ---

# TESTS_grid_number_density(1000, 10000)

# ----------------------------------------------------------------------
#            GRID N2 NUMBER DENSITY MEASUREMENTS - INTERPOLATION
# ----------------------------------------------------------------------
# The measurements below is made for the grid_number_density
# function, and is optimized to minimize the error on the interpolation.
#
# See below the measurements descriptions :
#
#
# ----------------------------------------------------------------------



# --- Measuring Functions ---

def FIGURES_grid_number_density_interpolation(
        nb_heights: int,
        error_points_measurements: list,
        errors: list) -> None:
    """Plot the relative interpolation error of every grid versus the height.

    Everything is on a single figure, with markers that are not linked. A
    horizontal line shows the theoretical minimum of the maximum error for
    this number of heights (see the report).

    Args:
        nb_heights: Number of heights in each grid.
        error_points_measurements: Heights in meters at which the
            interpolation is measured.
        errors: Rows of [grid name, relative error], in the same order as
            the measurement points for each grid name.

    """
    heights = np.array(error_points_measurements)

    # E_min = (integral of sqrt(|L''|))^2 / (8 * (N - 1)^2), the integral
    # being the last value of phi in each zone.
    integral = sum(
        env._operations_on_zone(lower, upper, mesh, molar_mass, "N2")[0][-1]
        for lower, upper, mesh, molar_mass in (
            (env_const.table_5[0][0], env_const.discontinuity_point_1,
             5000, env_const.M_o),
            (env_const.discontinuity_point_1, env_const.table_5[5][0],
             20001, env_const.table_3["N2"][0])))
    theoretical_minimum = integral**2 / (8 * (nb_heights - 1)**2)

    colors = ["blue", "red", "green", "orange", "purple", "brown"]
    # Names of the grids, without duplicates and in the order of the tests
    names = list(dict.fromkeys(name for name, _ in errors))

    plt.figure()
    for index, name in enumerate(names):
        values = np.array(
            [error for error_name, error in errors if error_name == name])
        plt.plot(heights, values, linestyle="none", marker="x",
                 color=colors[index % len(colors)], label=name)
    plt.axhline(theoretical_minimum, color="black", linestyle="--",
                label="Lowest possible max error of any grid "
                      f"({theoretical_minimum:.2e})")
    plt.yscale("log")
    # A point on a node has an error close to 0: it would crush the axis
    plt.ylim(bottom=1e-10)
    plt.xlabel("Altitude Z (m)")
    plt.ylabel("Relative interpolation error")
    plt.title("Relative error of the N2 number density interpolation\n"
              f"{nb_heights} heights per grid, {len(heights)} "
              "measurement points")
    plt.grid(True)
    plt.legend()

    plt.show()

# --- Testing values ---

def TESTVALUES1_naive_grid_interpolation(
        nb_heights: int,
        precision: int
        ) -> np.ndarray:
    """Create a naive, evenly spaced grid."""
    naive_height_grid = np.linspace(
        env_const.table_5[0][0],
        env_const.table_5[5][0],
        nb_heights)

    naive_grid_number_density = env.grid_number_density(naive_height_grid, "N2")

    return naive_grid_number_density

def TESTVALUES2_optimized_grid_interpolation(
        nb_heights: int,
        precision: int
        ) -> np.ndarray:
    """Create the optimal grid to minimize error on the interpolation."""
    optimal_height_grid = env.optimal_heights_number_density(
        nb_heights,
        precision,
        "N2"
        )

    optimal_grid_number_density = env.grid_number_density(
        optimal_height_grid, "N2"
        )

    return optimal_grid_number_density

TESTING_VALUES_INTERPOLATION = {
    "Evenly spaced grid": TESTVALUES1_naive_grid_interpolation,
    "Optimize spaced grid": TESTVALUES2_optimized_grid_interpolation
}

# --- Tests ---

def TESTS_grid_number_density_interpolation(
        nb_heights: int,
        precision: int,
        error_points_measurements: list):
    """Measuring the testing values."""
    # Initialization
    chronos_grid = []
    chronos_computation = []
    errors = []

    for name, test in TESTING_VALUES_INTERPOLATION.items():
        # Timing
        start = time.perf_counter()
        grid = test(nb_heights, precision)
        end = time.perf_counter()
        chrono = end - start
        chronos_grid.append([name, chrono])

        # Interpolation error
        for height in error_points_measurements:
            start1 = time.perf_counter()
            reference = env.number_density_N2(height)
            end1 = time.perf_counter()
            chrono1 = end1 - start1

            start2 = time.perf_counter()
            interpolation = env.interpolate_number_density(height, grid)
            end2 = time.perf_counter()
            chrono2 = end2 - start2

            chronos_computation.append([name, chrono1, chrono2])
            errors.append([name, abs(interpolation - reference) / reference])

    # Figures
    FIGURES_grid_number_density_interpolation(
        nb_heights, error_points_measurements, errors)

    # Results
    points = np.array(error_points_measurements)
    error_criteria = {
        "max": np.max,
        "mean": np.mean,
        "rms": lambda values: np.sqrt(np.mean(values**2)),
        "std": np.std
        }
    results = {}
    for name, chrono_grid in chronos_grid:
        values = np.array([error for error_name, error in errors
                           if error_name == name])
        times = np.array([row[1:] for row in chronos_computation
                          if row[0] == name])
        results[name] = {
            criterion: function(values)
            for criterion, function in error_criteria.items()
            }
        results[name]["worst at"] = points[np.argmax(values)]
        results[name]["grid (s)"] = chrono_grid
        results[name]["exact (ms)"] = 1e3 * times[:, 0].mean()
        results[name]["interp (ms)"] = 1e3 * times[:, 1].mean()

    line = "=" * 78
    print(f"\n{line}\nN2 NUMBER DENSITY - INTERPOLATION MEASUREMENTS\n{line}")
    print("Parameters:")
    print(f"  heights in each grid : {nb_heights}")
    print(f"  precision            : {precision} (optimized grid only)")
    print(f"  measurement points   : {len(points)}, from "
          f"{points.min():.0f} m to {points.max():.0f} m")

    print("\nRelative error |interpolation - exact| / exact")
    print(f"{'grid':<24}"
          + "".join(f"{criterion:>12}" for criterion in error_criteria)
          + f"{'worst at (m)':>16}")
    for name, result in results.items():
        print(f"{name:<24}"
              + "".join(f"{result[criterion]:>12.3e}"
                        for criterion in error_criteria)
              + f"{result['worst at']:>16.0f}")

    print("\nExecution time (mean per point for exact and interpolation)")
    print(f"{'grid':<24}{'grid (s)':>12}{'exact (ms)':>14}"
          f"{'interp (ms)':>14}{'speed-up':>14}")
    for name, result in results.items():
        speed_up = result["exact (ms)"] / result["interp (ms)"]
        print(f"{name:<24}{result['grid (s)']:>12.2f}"
              f"{result['exact (ms)']:>14.3f}"
              f"{result['interp (ms)']:>14.4f}"
              f"{speed_up:>13.0f}x")

    print("\nBest grid for each criterion (the lowest value):")
    for criterion in [*error_criteria, "grid (s)", "interp (ms)"]:
        best = min(results, key=lambda name: results[name][criterion])
        print(f"  {criterion:<12}: {best} ({results[best][criterion]:.3g})")
    print(line)

# --- Execution ---

# errors_points_measurements = np.linspace(
#     env_const.table_5[0][0],
#     env_const.table_5[5][0],
#     500)
# TESTS_grid_number_density_interpolation(901, 20001, errors_points_measurements)

# ----------------------------------------------------------------------
#                 NUMBER DENSITY SPECIES GRID CONSTRUCTOR
# ----------------------------------------------------------------------
# This is not for measurement but only functions to creates/recreates
# optimal grid if needed, to test different parameters for example.
# ----------------------------------------------------------------------

def grid_number_density_constructor(
    nb_heights: int,
    precision: int,
    specie: str
    ) -> np.ndarray:
    """Create the optimal grid for the specified species."""
    optimal_height_grid = env.optimal_heights_number_density(
        nb_heights,
        precision,
        specie
        )

    optimal_grid_number_density = env.grid_number_density(
        optimal_height_grid, specie
        )

    return optimal_grid_number_density

def save_grid(grid: np.ndarray, directory: str, file_name: str) -> Path:
    """Save a grid in a .npy file."""
    path = Path(directory) / file_name
    if path.suffix != ".npy":
        path = path.with_suffix(".npy")
    np.save(path, grid)

    return path

#grid_N2 = grid_number_density_constructor(901, 20001, "N2")
#grid_O2 = grid_number_density_constructor(901, 20001, "O2")
#grid_O  = grid_number_density_constructor(901, 20001, "O")
#grid_Ar = grid_number_density_constructor(901, 20001, "Ar")
#grid_He = grid_number_density_constructor(901, 20001, "He")
#grid_H = grid_number_density_constructor(901, 20001, "H")

directory_number_density_grid = None # Put your own directory here

#save_grid(grid_N2, directory_number_density_grid,
#           "optimal_grid_N2_901_20001")
#save_grid(grid_O2, directory_number_density_grid,
#           "optimal_grid_O2_901_20001")
#save_grid(grid_O,  directory_number_density_grid,
#           "optimal_grid_O_901_20001")
#save_grid(grid_Ar, directory_number_density_grid,
#           "optimal_grid_Ar_901_20001")
#save_grid(grid_He, directory_number_density_grid,
#           "optimal_grid_He_901_20001")
#save_grid(grid_H,  directory_number_density_grid,
#           "optimal_grid_H_901_20001")

# ----------------------------------------------------------------------
#                       PRESSURE GRID CONSTRUCTOR
# ----------------------------------------------------------------------
# This is not for measurement but only functions to creates/recreates
# optimal grid if needed, to test different parameters for example.
# ----------------------------------------------------------------------

def pressure_grid_constructor(
    nb_heights: int,
    precision: int
    ) -> np.ndarray:
    """Create the optimal pressure grid."""
    optimal_height_grid = env.optimal_heights_pressure(nb_heights,precision)

    optimal_pressure_grid = env._pressure_grid(optimal_height_grid)
    optimal_pressure_grid[:, 1] = np.log(optimal_pressure_grid[:, 1])

    return optimal_pressure_grid

pressure_grid = pressure_grid_constructor(901, 20001)
directory_pressure_grid = None # Put your own directory here
save_grid(pressure_grid, directory_pressure_grid,
          "optimal_log_pressure_grid_901_20001")
