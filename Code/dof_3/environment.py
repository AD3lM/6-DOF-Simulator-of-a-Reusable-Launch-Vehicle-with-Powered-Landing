#!/usr/bin/env python3
"""Implement the equations for the atmosphere, the gravitation, the wind.

Author: Adrien Delmas
Date: 15/12/2026
Description: Use the US76 documentation for the modelisation of the
             atmosphere. The gravity will be modelized by the WGS-84
             modelisation.
"""

# Library
from types import NoneType

import numpy as np
import scipy.integrate as integrate

import dof_3.constants as env_const
import tools.checking as check

# TODO: At the end of the implementation of the environment, compute the
# time of execution, reduce it, and ensure the checkings are made only
# once before all of the computation.

# =================================
#             ALTITUDE
# =================================

def altitude_conversion(
        Z: int | float | np.number | None,
        H: int | float | np.number | None
        ) -> int | float | np.number:
    """Convert altitude in different referentials.

    It converts the geometric height to geopotential altitude and
    vice versa. One argument need to be None to give the direction of
    the conversion.

    Args:
        Z: Geometric heights in meters.
        H: Geopotential altitude in meters.

    Returns:
        The converted value in meters.

    Raises:
        ValueError: Z or H is out of their intervals.
        TypeError: If H or Z are not int, float, np.number or None type.

    """
    # Checking
    check.check_type([H, Z], (int, float, np.number, NoneType))

    if Z is None and isinstance(H, (int, float, np.number)):
        # Checking
        check.check_interval([H], [[0, env_const.ro-0.001]])

        return env_const.ro * H / (env_const.ro - H)

    elif H is None and isinstance(Z, (int, float, np.number)):
        # Checking
        check.check_interval([Z], [[0, np.inf]])

        return Z * env_const.ro / (env_const.ro + Z)

    else:
        raise ValueError("Geometric heights and Geopotential altitude "
                         "can't be both None or both a number."
                         f"H = {H}, Z = {Z}")

# =================================
#            TEMPERATURE
# =================================

def _molecular_scale_temperature(
        Z: int | float | np.number
        ) -> int | float | np.number:
    """Compute the molecular scale temperature at a geopotential height.

    This is compliant with the US76 documentation, read it for more
    information. The molecular scale temperature for the seven layers
    have been pre computed in the constants.py file to save execution.
    This modelisation is for heights above the surface and below 86km
    (geometric height).

    Args:
        Z: Geometric altitude in meters.

    Returns:
        The molecular scale temperature at the specified geopotential
        height.

    Raises:
        ValueError: Z is out of its interval.
        TypeError: If Z is not an int, a float or a np.number.

    """
    # Checking
    check.check_type([Z], (int, float, np.number))
    check.check_interval([Z], [[0, 86000]])

    # Listing the keys of the constant dictionnary
    list_keys = list(env_const.geopotential_heights.keys())

    # Converting to geopotential height
    H = altitude_conversion(Z, None)

    # Looping from the highest lower_bound to the lowest (len - 2)
    for index in range(len(env_const.geopotential_heights) - 2, -1, -1):
        # Matching the layer at which stands H
        lower_bound = list_keys[index]
        if lower_bound <= H:
            return env_const.molecular_scale_temperature[index] \
                + env_const.geopotential_heights[lower_bound] \
                * (H - lower_bound)

def _isothermal_layer_temperature(Z: int | float | np.number) -> float :
    """Compute the temperature for the isothermal layer (86-91km)."""
    # Checking
    check.check_type([Z], (int, float, np.number))
    check.check_interval(
        [Z], [[env_const.table_5[0][0], env_const.table_5[1][0]]]
        )

    # T7 = TM7 * M / Mo, Mo = 0.999579, see the documentation
    return env_const.molecular_scale_temperature[-1] * 0.999579

def _ellipse_layer_temperature(
        Z: int | float | np.number
        ) -> int | float | np.number:
    """Compute the temperature for the ellipse layer (91-110km).

    Args:
        Z: Geometric altitude in meters.

    Returns:
        The temperature at the specified geometric height.

    Raises:
        ValueError: Z is out of its interval.
        TypeError: If Z is not an int, a float or a np.number.

    """
    # Checking
    check.check_type([Z], (int, float, np.number))
    check.check_interval(
        [Z], [[env_const.table_5[1][0], env_const.table_5[2][0]]]
        )

    return env_const.Tc + env_const.A * \
           (1 - ((Z - env_const.table_5[1][0]) / env_const.a)**2)**0.5

def _positive_gradient_temperature(
        Z: int | float | np.number
        ) -> int | float | np.number:
    """Compute the temperature for the positive gradient layer (110-120km).

    Args:
        Z: Geometric altitude in meters.

    Returns:
        The temperature at the specified geometric height.

    Raises:
        ValueError: Z is out of its interval.
        TypeError: If Z is not an int, a float or a np.number.

    """
    # Checking
    check.check_type([Z], (int, float, np.number))
    check.check_interval(
        [Z], [[env_const.table_5[2][0], env_const.table_5[3][0]]]
        )

    # Variables
    Z9 = env_const.table_5[2][0]
    L_k9 = env_const.table_5[2][1]

    return env_const.T9 + L_k9 * (Z - Z9)

def _exponential_temperature(
        Z: int | float | np.number
        ) -> int | float | np.number:
    """Compute the temperature for the exponential layer (120-1000km).

    Args:
        Z: Geometric altitude in meters.

    Returns:
        The temperature at the specified geometric height.

    Raises:
        ValueError: Z is out of its interval.
        TypeError: If Z is not an int, a float or a np.number.

    """
    # Checking
    check.check_type([Z], (int, float, np.number))
    check.check_interval(
        [Z],
        [[env_const.table_5[3][0], env_const.table_5[5][0]]]
    )

    # Variables
    Z10 = env_const.table_5[3][0]
    xi = (Z - Z10) * (env_const.ro + Z10) / (env_const.ro + Z)

    return env_const.T_inf - (env_const.T_inf - env_const.T10) \
            * np.exp(-env_const.lambda_exptemp * xi)


# Upper bound: function associated
LAYERS_TEMPERATURE = {
    env_const.table_5[0][0]: _molecular_scale_temperature,
    env_const.table_5[1][0]: _isothermal_layer_temperature,
    env_const.table_5[2][0]: _ellipse_layer_temperature,
    env_const.table_5[3][0]: _positive_gradient_temperature,
    env_const.table_5[5][0]: _exponential_temperature
}

def temperature_us76(
        Z: int | float | np.number
        ) -> int | float | np.number:
    """Compute the temperature for the US76 model.

    The US76 atmosphere is divided in two parts for temperature,
    the first one is the molecular scale temperature and goes from the
    surface to 86km of geometric height. It is itself sliced into several
    layers.
    The second part is the kinetic temperature and goes frome 86km to
    1000km. It is also sliced into several layers with different formulas.

    Args:
        Z: Geometric altitude in meters.

    Returns:
        The temperature at the specified geometric height.

    Raises:
        ValueError: Z is out of its interval.
        TypeError: If Z is not an int, a float or a np.number.

    """
    # Checking
    check.check_type([Z], (int, float, np.number))
    check.check_interval([Z], [[0, env_const.table_5[5][0]]])

    # Exception : Z = 86000m, we return T7
    if Z == 86000:
        return _isothermal_layer_temperature(Z)

    # Calling the function matching the geometric height
    for upper_bound_height, matching_function in LAYERS_TEMPERATURE.items():
        if upper_bound_height >= Z:
            return matching_function(Z)

# =================================
#             PRESSURE
# =================================

def _pressure_86km(
        Z: int | float | np.number
        ) -> int | float | np.number:
    """Compute the pressure for geometric height between 0 and 86 km.

    The formula use geopotential height but the argument of the function is
    the geometric height so a conversion is made. Two formulas are used,
    one when the molecular scale temperature gradient is equal to zero and
    one when it is not.

    Args:
        Z: Geometric altitude in meters.

    Returns:
        The pressure at the specified geometric height.

    Raises:
        ValueError: Z is out of its interval.
        TypeError: If Z is not an int, a float or a np.number.

    """
    # Checking
    check.check_type([Z], (int, float, np.number))
    check.check_interval([Z], [[0, 86000]])

    # Listing the keys of the constant dictionnary
    list_keys = list(env_const.geopotential_heights.keys())
    # Converting to geopotential height
    H = altitude_conversion(Z, None)

    # Looping from the highest lower_bound to the lowest (len - 2)
    for index in range(len(env_const.geopotential_heights) - 2, -1, -1):

        # Matching the layer at which stands H
        lower_bound = list_keys[index]
        # Molecular scale temperature gradient
        # It helps choosing the right formula
        L_Mb = env_const.geopotential_heights[lower_bound]

        if lower_bound <= H:
            # Variables
            T_Mb = env_const.molecular_scale_temperature[index]
            P_b = env_const.P_b[index]
            H_b = lower_bound # For readability sake

            # First formula (33a)
            if L_Mb != 0:
                return  P_b * (T_Mb / (T_Mb + L_Mb * (H - H_b))) \
                        **(env_const.g_o_prime * env_const.M_o / \
                           (env_const.gas_R * L_Mb))

            # Second formula (33b)
            else:
                return P_b \
                    * np.exp(-env_const.g_o_prime * env_const.M_o \
                             * (H - H_b) / (env_const.gas_R * T_Mb))

def _gravitational_acceleration(
        Z: int | float | np.number
        ) -> int | float | np.number:
    """Compute the gravitational acceleration for different height values.

    Given a geometric height, we compute the gravitational acceleration
    using the equation number 17 in the US76 documentation.

    Args:
        Z: Geometric altitude in meters.

    Returns:
        The gravitational acceleration in m/s²

    Raises:
        ValueError: Z is out of its interval.
        TypeError: If Z is not an int, a float or a np.number.

    """
    # Checking
    check.check_type([Z], (int, float, np.number))
    check.check_interval([Z], [[0, 1000000]])

    # Variables
    g_o = env_const.g_o
    r_o = env_const.ro

    return g_o * (r_o / (r_o + Z))**2

def _isothermal_layer_temperature_gradient(
        Z: int | float | np.number
        ) -> float:
    """Compute the temperature gradient for the isothermal layer (86-91km)."""
    # Checking
    check.check_type([Z], (int, float, np.number))
    check.check_interval(
        [Z], [[env_const.table_5[0][0], env_const.table_5[1][0]]]
        )

    # Gradient null
    return 0.0

def _ellipse_layer_temperature_gradient(
        Z: int | float | np.number
        ) -> int | float | np.number:
    """Compute the temperature gradient for the ellipse layer (91-110km).

    Args:
        Z: Geometric altitude in meters.

    Returns:
        The temperature gradient at the specified geometric height in K/m.

    Raises:
        ValueError: Z is out of its interval.
        TypeError: If Z is not an int, a float or a np.number.

    """
    # Checking
    check.check_type([Z], (int, float, np.number))
    check.check_interval(
        [Z], [[env_const.table_5[1][0], env_const.table_5[2][0]]]
        )

    # Variables
    A = env_const.A
    a = env_const.a
    Z8 = env_const.table_5[1][0]

    return - A / a \
            * ((Z - Z8) / a) \
            * (1 - ((Z - Z8)/a)**2)**(-0.5)

def _positive_gradient_temperature_gradient(
        Z: int | float | np.number
        ) -> int | float | np.number:
    """Compute the temperature gradient for the + gradient layer (110-120km).

    Args:
        Z: Geometric altitude in meters.

    Returns:
        The temperature gradient at the specified geometric height in K/m.

    Raises:
        ValueError: Z is out of its interval.
        TypeError: If Z is not an int, a float or a np.number.

    """
    # Checking
    check.check_type([Z], (int, float, np.number))
    check.check_interval(
        [Z], [[env_const.table_5[2][0], env_const.table_5[3][0]]]
        )

    return env_const.table_5[2][1]

def _exponential_temperature_gradient(
        Z: int | float | np.number
        ) -> int | float | np.number:
    """Compute the temperature gradient for the exponential layer (120-1000km).

    Args:
        Z: Geometric altitude in meters.

    Returns:
        The temperature gradient at the specified geometric height in K/m.

    Raises:
        ValueError: Z is out of its interval.
        TypeError: If Z is not an int, a float or a np.number.

    """
    # Checking
    check.check_type([Z], (int, float, np.number))
    check.check_interval(
        [Z],
        [[env_const.table_5[3][0], env_const.table_5[5][0]]]
    )

    # Variables
    lambda_exp = env_const.lambda_exptemp
    T_inf = env_const.T_inf
    T_10 = env_const.T10
    ro = env_const.ro
    Z10 = env_const.table_5[3][0]
    xi = (Z - Z10) * (ro + Z10) / (ro + Z)

    return lambda_exp * (T_inf - T_10) \
            * ((ro + Z10) / (ro + Z))**2\
            * np.exp(-lambda_exp * xi)

# Upper bound: function associated
LAYERS_TEMPERATURE_GRADIENT = {
    env_const.table_5[1][0]: _isothermal_layer_temperature_gradient,
    env_const.table_5[2][0]: _ellipse_layer_temperature_gradient,
    env_const.table_5[3][0]: _positive_gradient_temperature_gradient,
    env_const.table_5[5][0]: _exponential_temperature_gradient
}

def _temperature_gradient(
        Z: int | float | np.number
        ) -> int | float | np.number :
    """Compute the temperature gradient from 86 to 1000km.

    It implements equations 26, 28, 30 and 32 to compute temperature
    gradient at different height layers.

    Args:
        Z: Geometric altitude in meters.

    Returns:
        The temperature gradient at the specified geometric height in K/m.

    Raises:
        ValueError: Z is out of its interval.
        TypeError: If Z is not an int, a float or a np.number.

    """
    # Checking
    check.check_type([Z], (int, float, np.number))
    check.check_interval([Z], [
        [env_const.table_5[0][0], env_const.table_5[5][0]]
        ])

    # Calling the function matching the geometric height
    for upper_bound_height, matching_function \
    in LAYERS_TEMPERATURE_GRADIENT.items():
        if upper_bound_height >= Z:
            return matching_function(Z)

def _eddy_coeff_region_a(Z: int | float | np.number) -> int:
    """eddy-diffusion coefficient between 86 and 95km, in m²/s."""
    # Checking
    check.check_type([Z], (int, float, np.number))
    check.check_interval([Z], [
        [env_const.eddy_diff_coef_regions[0],
         np.nextafter(env_const.eddy_diff_coef_regions[1],
                      env_const.eddy_diff_coef_regions[1] - 1)]
        ])
    return 120

def _eddy_coeff_region_b(
        Z: int | float | np.number
        ) -> int | float | np.number:
    """eddy-diffusion coefficient between 95 and 115km, in m²/s."""
    # Checking
    check.check_type([Z], (int, float, np.number))
    check.check_interval([Z], [
        [env_const.eddy_diff_coef_regions[1],
         np.nextafter(env_const.eddy_diff_coef_regions[2],
                      env_const.eddy_diff_coef_regions[2] - 1)]
        ])

    # Variable
    K7 = 120

    return K7 * np.exp(1 - 400000000 / (400000000 - (Z - 95000)**2))

def _eddy_coeff_region_c(Z: int | float | np.number) -> int:
    """eddy-diffusion coefficient between 115 and 1000km, in m²/s."""
    # Checking
    check.check_type([Z], (int, float, np.number))
    check.check_interval([Z], [
        [env_const.eddy_diff_coef_regions[2],
         env_const.eddy_diff_coef_regions[3]]
        ])

    return 0

# Upper bound: function associated
REGIONS_EDDY = {
    env_const.eddy_diff_coef_regions[1]: _eddy_coeff_region_a,
    env_const.eddy_diff_coef_regions[2]: _eddy_coeff_region_b,
    np.nextafter(env_const.eddy_diff_coef_regions[3],
                 np.inf): _eddy_coeff_region_c
}

def _eddy_coeff_diff(
        Z: int | float | np.number
        ) -> int | float | np.number:
    """Compute the height-dependent, eddy-diffusion coefficient (86-1000km).

    The eddy-diffusion coefficient has three different formulas for its
    three different regions :
    region A -> 86-95km; region B -> 95-115km; region C -> 115-1000km.

    Args:
        Z: Geometric altitude in meters.

    Returns:
        The eddy-diffusion coefficient in m²/s

    Raises:
        ValueError: Z is out of its interval.
        TypeError: If Z is not an int, a float or a np.number.

    """
    # Checking
    check.check_type([Z], (int, float, np.number))
    check.check_interval([Z], [
        [env_const.eddy_diff_coef_regions[0],
         env_const.eddy_diff_coef_regions[3]]
        ])

    # Calling the function matching the geometric height
    for upper_bound_height, matching_function \
    in REGIONS_EDDY.items():
        if upper_bound_height > Z:
            return matching_function(Z)

def number_density_N2(
        Z: int | float | np.number
        ) -> int | float | np.number:
    """Compute the number density of N2.

    It implements the precise formula written in the US76 standard for N2.
    This function can be really long to compute for the whole simulation
    so it will stand as a reference. The idea is to use this really
    accurate but slow function to create a grid of number densities
    for N2 from 86 to 1000km so we can use it as a reference to
    interpolate values during the simulation.

    Args:
        Z: Geometric altitude in meters.

    Returns:
        The number density in m^-3

    Raises:
        ValueError: Z is out of its interval.
        TypeError: If Z is not an int, a float or a np.number.

    """
    # Checking
    check.check_type([Z], (int, float, np.number))
    check.check_interval([Z], [[env_const.table_5[0][0],
                               env_const.table_5[5][0]]])

    # Function to integrate
    def integrand(x, Rstar):
        g = _gravitational_acceleration(x)
        T = temperature_us76(x)
        M = env_const.M_o if x <= env_const.discontinuity_point_1 \
        else env_const.table_3["N2"][0]
        return (M * g / (Rstar * T))

    # Variables
    nb_dens_N2_7 = env_const.table_9["N2"]
    Z7 = env_const.table_5[0][0]
    T7 = _isothermal_layer_temperature(Z7)
    Rstar = env_const.gas_R
    T = temperature_us76(Z)

    integral_z = integrate.quad(integrand, Z7, Z, args=(Rstar,),
                                points=[env_const.discontinuity_point_1])

    return nb_dens_N2_7 * (T7 / T) * np.exp(-integral_z[0])

def grid_number_density(
        heights: np.ndarray,
        specie: str
        ) -> np.ndarray:
    """Create the number density grid.

    This will compute several number density for different altitude
    and save it in a array of arrays. This is a one time function use to
    compute number density at any heights.
    This implementation is explicit but suboptimal because it computes
    multiple times the same integrals. Since it is a one time function,
    this is not important.

    Args:
        heights: The height at which we compute, in meters.
        specie: The specie concerned.

    Returns:
        The grid of number of density in m^-3, for different heights.
        [
            [height 1, number density 1],
            [height 2, number density 2],
            [height 3, number density 3]
            ...
        ].

    Raises:
        ValueError: If any of the following occur:
            * One height is out of bound.
            * One height is not greater than the previous one.
        TypeError: If any of the following occur:
            * The heights array is not a np.ndarray.
            * One height or more are not an integer or a float.

    """
    # Checkings
    check.check_type([heights], (np.ndarray,))
    check.check_heights(heights,
                    [env_const.table_5[0][0], env_const.table_5[5][0]])

    grid = []
    if specie == "N2":
        for height in heights:
            grid.append([height, number_density_N2(height)])
    elif specie == "H":
        for height in heights:
            grid.append([height, _number_density_H(height)])
    else:
        for height in heights:
            grid.append([height, _number_density(specie, height)])

    return np.array(grid)

def _inside_integral_eq35(
        height: int | float | np.number,
        specie: str
    ) -> int | float | np.number | NoneType:
    """Compute the function inside the integral of equation 35.

    Args:
        height: Height at which the function is evaluated.
        specie: Specie for which the function is evaluated.

    Returns:
        The function value.

    """
    # Variable
    specie_coeff = env_const.table_7[specie]

    # Part of the computation
    part_1 = _f_eq36(height, specie)
    part_2 = _nb_dens_profile_adj(height, specie_coeff)

    return part_1 + part_2

def _Lprime_thin_grid(
        specie: str,
        heights: int | float | np.number,
        M: float | NoneType
        ) -> list:
    """Compute the Lprime grid for a thin mesh.

    L' is different for N2 and H than it is for the other species.

    Args:
        specie: The specie specified.
        heights: The grid of heights at which to evaluate L'.
        M: The molar mass of the specie. Only used for N2.

    Returns:
        The grid of L'.

    """
    # Variable
    Lprime_thin_grid = []
    Rstar = env_const.gas_R
    M_H = env_const.M_H
    phi_H = env_const.phi

    # Particular case for N2
    if specie == "N2":
        for height in heights:
            # Variables
            g = _gravitational_acceleration(height)
            T = temperature_us76(height)
            Tprime = _temperature_gradient(height)
            # L'
            Lprime_thin_grid.append(-((M * g / (Rstar * T)) + Tprime/T))

    # Particular case for H
    elif specie == "H":
        for height in heights:
            # Variables
            g = _gravitational_acceleration(height)
            T = temperature_us76(height)
            alpha = env_const.table_6["H"][0]
            Tprime = _temperature_gradient(height)
            D_H = _molecular_diff_coeff(height, specie)
            n_H = _number_density_H(height)
            # L'
            barometric_part = -g * M_H / (Rstar * T)
            thermal_part = -(1 + alpha) * (Tprime / T)
            flux_part = -phi_H / (D_H * n_H)
            Lprime_thin_grid.append(
                    barometric_part + thermal_part + flux_part
                )

    # Default case, for O, O2, Ar, He
    else:
        for height in heights:
            # Variables
            T = temperature_us76(height)
            Tprime = _temperature_gradient(height)
            # L'
            Lprime_thin_grid.append(-_inside_integral_eq35(height, specie)
                                    - Tprime/T)

    return Lprime_thin_grid

def _operations_on_zone(
        lower_bound: int,
        upper_bound: int,
        mesh_points: int,
        M: float | NoneType,
        specie: str
        ) -> tuple[np.ndarray, np.ndarray]:
    """Make operations on the two continuous zone for density number grid.

    Compute the L' grid precisely, then computing L", the weights and then
    the phi function which helps determine the optimal height grid spacing
    to ensure minimal error for any density number computed at any height.

    Args:
        lower_bound: The lower bound of the interval defining the L' grid.
        upper_bound: The upper bound of the interval defining the L' grid.
        mesh_points: Number of points of the L' grid. 20001 is optimal.
        M: Molar mass of the coresponding zone. (discontinuity point).
        specie: The specie treated.

    Returns:
        The phi function and the height grid, in this order.

    Raises:
        TypeError: If any of the following occur:
                * The bounds and/or the mesh points are not an int.
                * The molar mass is not a float.
        ValueError: the upper bound is lower or equal to the lower bound.

    """
    # Checkings
    check.check_type([lower_bound, upper_bound, mesh_points], (int, ))
    check.check_type([M], (float, NoneType))
    check.check_greaterthan(upper_bound, lower_bound)
    check.check_notequalto(lower_bound, upper_bound)

    # Computing the thin L' grid
    height_thinLprimegrid = np.linspace(lower_bound, upper_bound, mesh_points)
    Lprime_thin_grid = _Lprime_thin_grid(specie, height_thinLprimegrid, M)

    # Computing L"
    Lsecond_thing_grid = np.gradient(
            Lprime_thin_grid,
            height_thinLprimegrid
        )

    # Computing the weights
    weights = np.sqrt(np.maximum(np.abs(Lsecond_thing_grid), 1e-20))

    # Computing phi
    phi = integrate.cumulative_trapezoid(weights,
                                         height_thinLprimegrid,
                                         initial=0)

    return phi, height_thinLprimegrid

def optimal_heights_number_density(
        nb_points: int,
        precision: int,
        specie: str
        ) -> np.ndarray:
    """Compute optimal height distribution to minimize interpolation error.

    The optimal is defined in the related section of the report. Read it
    for more information on the demonstration.

    Args:
        nb_points: The number of point desired, composing the optimal
        heights grid.
        precision: The number of point for the L' thin grid.
        specie: The specie concerned by the computation.

    Returns:
        The optimal height grid to minimize the interpolation error over
        the number density value.

    Raises:
        ValueError: If any of the following occur:
                * nb_points is not enough to ensure a good precision.
                * precision is not enough to ensure a good precision.

    """
    # Checkings
    check.check_type([nb_points, precision], (int, ))
    check.check_greaterthan(precision, 5000)
    check.check_greaterthan(nb_points, 100)

    # Variables
    precision_per_zone = []
    phi_per_zone = []
    heights_per_zone = []
    intervals = []
    I_list = []
    inverted = []
    inverted_concatenate = []

    # Zones where the functions are continuous
    if specie == "O":
        zone_boundaries = [
            env_const.table_5[0][0],
            env_const.discontinuity_point_2,
            env_const.discontinuity_point_1,
            env_const.table_5[5][0]
        ]
    elif specie == "H":
        zone_boundaries = [
            env_const.lower_bound_H,
            env_const.table_5[4][0],
            env_const.table_5[5][0]
        ]
    else:
        zone_boundaries = [
            env_const.table_5[0][0],
            env_const.discontinuity_point_1,
            env_const.table_5[5][0]
        ]

    prev_boundary = zone_boundaries[0]

    # Operations on the zones
    for prev_zone, zone in zip(zone_boundaries[:-1], zone_boundaries[1:], strict=False):
        precision_per_zone.append(round(
            (zone - prev_zone) * precision \
            / (zone_boundaries[-1] - zone_boundaries[0])
            )
        )

    # For N2 only, the formula is different and M is used
    if specie == "N2":
        for boundary, precision_zone \
        in zip(zone_boundaries[1:], precision_per_zone, strict=False):
            M = env_const.M_o if boundary == env_const.discontinuity_point_1\
                              else env_const.table_3["N2"][0]
            phi, heights = _operations_on_zone(
                                prev_boundary,
                                boundary,
                                precision_zone,
                                M,
                                specie
                            )

            # For the current zone
            phi_per_zone.append(phi)
            heights_per_zone.append(heights)

            # To prepare next zone
            prev_boundary = boundary

    # Same formula for the rest of the species
    else:
        for boundary, precision_zone \
        in zip(zone_boundaries[1:], precision_per_zone, strict=False):
            phi, heights = _operations_on_zone(
                                prev_boundary,
                                boundary,
                                precision_zone,
                                None,
                                specie
                            )

            # For the current zone
            phi_per_zone.append(phi)
            heights_per_zone.append(heights)

            # To prepare the next zone
            prev_boundary = boundary

    # Number of interval
    I_sum = sum(phi[-1] for phi in phi_per_zone)
    for phi in phi_per_zone[:-1]:
        I_phi = phi[-1]

        # Saving data
        intervals.append(round((nb_points - 1) * I_phi / I_sum)
            )
        I_list.append(I_phi)

    # Adding the last element
    nb_points_left = sum(points for points in intervals)
    intervals.append((nb_points - 1) - nb_points_left)
    I_list.append(phi_per_zone[-1][-1])

    # Inverting
    for interval, I_element, phi, heights in \
    zip(intervals, I_list, phi_per_zone, heights_per_zone, strict=False):
        evenly_spaced = np.linspace(0, I_element, interval + 1)
        inverted.append(np.interp(evenly_spaced, phi, heights))

    # Concatenating the zones
    inverted_concatenate.append(inverted[0])
    for zone_inverted in inverted[1:]:
        inverted_concatenate.append(zone_inverted[1:])

    optimal_heights = np.concatenate(inverted_concatenate)

    return optimal_heights

def interpolate_number_density(
        height: int | float | np.number,
        grid: np.ndarray
        ) -> np.number:
    """Compute the number density for the specified height.

    It uses the pre computed grid for number density and interpolates
    it to get the number density at the specified height. It assumes that
    the grid comes from the function grid_number_density or the other
    one for the rest of the species, which integrates checkings ensuring
    no errors is made. Another grid coming from elsewhere is not guaranteed
    to be correct and could lead to silent errors.

    Args:
        height: The height at which number density is computed, in meter.
        grid: The pre computed grid of number density.

    Returns:
        Number density at the specified height, in m^{-3}.

    Raises:
        TypeError: The height is not an int, a float or a np.number.
        ValueError: The height is out of the interval covered by the grid.

    """
    # Checkings
    check.check_type([height], (int, float, np.number))
    check.check_interval([height], [[grid[0][0], grid[-1][0]]])

    # Axes
    heights_grid = grid[:, 0]
    number_density_grid = np.log(grid[:, 1])

    return np.exp(np.interp(height, heights_grid, number_density_grid))

def _nb_dens_profile_adj(
        height: int | float | np.number,
        specie_coeff: list
        ) -> int | float | np.number:
    """Implement the empirical equation (37).

    This expression is for the four species O, O2, Ar and He.
    They each have their own coefficients registered in the
    constants.py file. This is a hot function, so checkings
    are assumed passed before.

    Args:
        specie_coeff: Coefficient for the specified species from table 7.
        height: Height at which to evaluates the equation.

    Returns:
        The computed value.

    """
    # Variables
    Qi = specie_coeff[0]
    qi = specie_coeff[1] if height <= 97000 else 0
    Ui = specie_coeff[2]
    ui = specie_coeff[3]
    Wi = specie_coeff[4]
    wi = specie_coeff[5]

    # Computing first part
    first_part = Qi * (height - Ui)**2 \
        * np.exp(-Wi * (height - Ui)**3)

    # Computing second part if necessary
    if qi != 0:
        second_part = qi * (ui - height)**2 \
        * np.exp(-wi * (ui - height)**3)

        return first_part + second_part
    else:
        return first_part

def _molecular_diff_coeff(
        height: int | float | np.number,
        specie: str
        ) -> int | float | np.number:
    """Molecular diffusion coefficient of the ith specie.

    Implement equation 8 of the US76 standard for the height dependent,
    molecular diffusion coefficient of the ith species.
    This is a hot function so checkings will be done before. Arguments are
    assumed right.

    Args:
        height: The height at which we evaluate it.
        specie: The ith species.

    Returns:
        The molecular diffusion coefficient for the specified specie
        and height.

    Raises:
        ValueError: If the specie specified is not accepted by the standard.

    """
    # Variables
    species_dep_const = env_const.table_6[specie]
    a_i = species_dep_const[1]
    b_i = species_dep_const[2]
    T = temperature_us76(height)
    sigma_ni = 0

    # sigma_ni is species dependent
    if specie in env_const.diffusing_through_N2:
        sigma_ni = interpolate_number_density(
            height, env_const.optimal_grid_N2
            )
    elif specie in env_const.diffusing_through_N2_O_O2:
        for element in ["N2", "O2", "O"]:
            sigma_ni += interpolate_number_density(
                            height, env_const.grid_species[element]
                        )
    elif specie in env_const.diffusing_through_N2_O_O2_Ar_He:
        for element in ["N2", "O2", "O", "Ar", "He"]:
            sigma_ni += interpolate_number_density(
                            height, env_const.grid_species[element]
                        )
    else:
        raise ValueError(f"The specie {specie} is not accepted for this"
                         "function. Only O, O2, Ar and He are.")

    return a_i / sigma_ni * (T / env_const.T_zero)**b_i

def _Mi(specie: str) -> int | float | np.number:
    """Return the correct Mi for the specie."""
    if specie != "O":
        table3_entry = env_const.table_3[specie]
        Mi = table3_entry[0]
    else :
        Mi = env_const.M_O
    return Mi

def _mean_molecular_weight(
        species: list,
        height: int | float | np.number
        ) -> int | float | np.number:
    """Compute the mean molecular weight.

    Implments equation 20 of the US76 standard.

    Args:
        species: list of the species used for the calculation.
        height: The specified height.

    Returns:
        The mean molecular weight of the air and O for the species
        considered, in kg/kmol.

    """
    sum_niMi = 0.0
    sum_ni = 0.0
    for specie in species:
        Mi = _Mi(specie)
        optimal_grid = env_const.grid_species[specie]
        ni = interpolate_number_density(height, optimal_grid)
        sum_niMi += ni * Mi
        sum_ni += ni

    return sum_niMi / sum_ni


def _f_eq36(
        height: int | float | np.number,
        specie: str
        ) -> int | float | np.number:
    """Implement the 36 equation.

    This is a function of the height that is used to compute the number
    density of species for the equation 35. This is a hot function so
    checkings will be done before. Arguments are assumed right.
    For O and O2 only, the mean molecular weight is equal to Average molar
    mass of air at sea level below 100km, and to the N2 molar mass above
    100km.

    Args:
        specie: The specified specie for the function.
        height: The specified height.

    Returns:
        The value of this function f at the specified height, in m**{-1}

    """
    # Variables
    g = _gravitational_acceleration(height)
    Rstar = env_const.gas_R
    T = temperature_us76(height)
    alpha_i = env_const.table_6[specie][0]
    dT_dZ = _temperature_gradient(height)
    K = _eddy_coeff_diff(height)
    Mi = _Mi(specie)
    M_N2 = env_const.table_3["N2"][0]

    if K != 0:
        # M
        if height > env_const.discontinuity_point_1:
            if specie in ["O", "O2"]:
                M = M_N2
            elif specie in ["Ar", "He"]:
                M = _mean_molecular_weight(["N2", "O", "O2"], height)
        else:
            M = env_const.M_o
        Di = _molecular_diff_coeff(height, specie)

        return g / (Rstar * T) * (Di / (Di + K)) \
                * (Mi + M * K / Di + (alpha_i * Rstar / g) * dT_dZ)
    else:
        # K=0 -> Di / (Di + K) = 1 and M * K / Di = 0
        return g / (Rstar * T) * (Mi + (alpha_i * Rstar / g) * dT_dZ)

def _number_density(
        specie: str, height: int | float | np.number
        ) -> int | float | np.number:
    """Compute the number density for the different species.

    It implements the equation 35 from the standard US76 for the 4 species :
    O, O2, Ar and He. N2 is already implemented in a separate function
    called _number_density_N2.

    Args:
        specie: The specie we compute the number density of.
        height: The specified height at which we compute the number density.

    Returns:
        The number density for a specie at a specified height, in m**{-3}.

    """
    # Variables
    n_i7 = env_const.table_9[specie]
    T_7 = env_const.T7
    T = temperature_us76(height)
    Z7 = env_const.table_5[0][0]

    # Function to integrate
    def _f(Z, specie):
        return _f_eq36(Z, specie) \
            + _nb_dens_profile_adj(Z, env_const.table_7[specie])

    # Integral
    integral, _ = integrate.quad(_f, Z7, height, args=(specie,),
                                points=[
                                    env_const.discontinuity_point_1,
                                    env_const.discontinuity_point_2
                                    ],
                                epsabs=1e-6)

    return n_i7 * (T_7 / T) * np.exp(-integral)

def _tau_eq40(height: int | float | np.number) -> int | float | np.number:
    """Compute tau, defined by equation 40 from US76 standard."""
    # Variables
    M_H = env_const.M_H
    Rstar = env_const.gas_R
    Z11 = env_const.table_5[4][0]

    def integrand(Z, MH, R):
        # Variables
        g = _gravitational_acceleration(Z)
        T = temperature_us76(Z)
        return (g * MH) / (R * T)

    # Integrating
    value, error = integrate.quad(integrand,
                                  Z11,
                                  height,
                                  args=(M_H, Rstar),
                                  epsabs=1e-6)

    return value

def _number_density_H(
        height: int | float | np.number
        ) -> int | float | np.number:
    """Compute the number density for H.

    It corresponds to the equation 39 of the US76 standard.
    Since the eddy coefficient for H is zero, some simplifications can be
    made, and they lead to this formula. In the standard, the integral is
    neglected for heights above 500km. However, when compared with and
    without this term, the discrepancy is 0.18% at 600km and 0.30% at
    1000km. In this implementation there will be no simplification of this
    kind.

    Args:
        height: The height at which to compute the number density, in meter.

    Returns:
        The number density of H, in m**{-3}.

    """
    # Variables
    nH_11 = env_const.nH_11
    phi_H = env_const.phi
    T_11 = env_const.T11
    alphaH = env_const.table_6["H"][0]
    tau_ext = _tau_eq40(height)
    Z11 = env_const.table_5[4][0]
    T_ext = temperature_us76(height)

    # Integrand
    def integrand(Z, phi, T11, alpha):
        # Variables
        T_int = temperature_us76(Z)
        DH = _molecular_diff_coeff(Z, "H")
        tau_int = _tau_eq40(Z)
        return (phi/DH) * (T_int/T11) ** (1 + alpha) * np.exp(tau_int)

    # Integrating
    value, error = integrate.quad(integrand,
                                  Z11,
                                  height,
                                  args=(phi_H, T_11, alphaH),
                                  epsabs=1e-6,
                                  epsrel=1e-6)

    return (nH_11 - value) * (T_11/T_ext) ** (1 + alphaH) * np.exp(-tau_ext)

def _Lprime_thin_grid_pressure(heights: list) -> list:
    """Compute the Lprime pressure grid for a thin mesh.

    L' is for the pressure : L'_P = T'/T + Σ wᵢ·Lᵢ'.
    The heights are assumed to be in ascending order, and H is computed
    for heights above 150km.

    Args:
        heights: Grid of heights at which to evaluate L', ascending order.

    Returns:
        The grid of L'.

    """
    # Variables
    LPprime = []
    Lprime_thin_grid = {}
    species = {"N2": 0, "O2": 0, "O": 0, "He": 0, "Ar": 0, "H": 0}

    # Li' computations
    for specie in species:
        if specie == "N2":
            # At discontinuity  point, M changes.
            zone_a = [height for height in heights 
                      if height <= env_const.discontinuity_point_1]
            zone_b = [height for height in heights 
                      if height > env_const.discontinuity_point_1]
            Lprime_a = _Lprime_thin_grid(specie, zone_a, env_const.M_o)
            Lprime_b = _Lprime_thin_grid(specie, zone_b, 
                                         env_const.table_3["N2"][0])
            # Li'
            Lprime_thin_grid[specie] = Lprime_a + Lprime_b

        elif specie == "H":
            # H starts at 150km
            LHprimeH_zero = [0 for height in heights 
                              if height < env_const.lower_bound_H]
            heights_H = [height for height in heights 
                         if height >= env_const.lower_bound_H]
            # Li'
            LHprime = _Lprime_thin_grid(specie, heights_H, None)
            Lprime_thin_grid[specie] = LHprimeH_zero + LHprime

        else:
            # Li'
            Lprime_thin_grid[specie] = _Lprime_thin_grid(specie, 
                                                         heights, 
                                                         None)

    # Weighted Liprime terms computations
    for height_index, height in enumerate(heights):
        # Variables
        T = temperature_us76(height)
        Tprime = _temperature_gradient(height)
        weighted_Liprime = []
         
        # Computing number density for each specie at this height
        for specie in species:
            if specie == "H" and height < env_const.lower_bound_H:
                ni = 0
            else :
                ni = interpolate_number_density(
                            height, 
                            env_const.grid_species[specie]
                        )
                
            species[specie] = ni

        number_density_sum = sum(species.values())

        # Sum of the product of the weight and Li'
        for specie in species:
            # Weight
            weight = species[specie] / number_density_sum

            weighted_Liprime.append(Lprime_thin_grid[specie][height_index] \
                                    * weight)

        # LPprime
        LPprime.append(Tprime/T + sum(weighted_Liprime))

    return LPprime

def optimal_heights_pressure(
        nb_points: int,
        precision: int
        ) -> np.ndarray:
    """Compute optimal height distribution to minimize interpolation error.

    The optimal is defined in the related section of the report. Read it
    for more information on the demonstration.

    Args:
        nb_points: The number of point desired, composing the optimal
        heights grid.
        precision: The number of point for the L' thin grid.
        specie: The specie concerned by the computation.

    Returns:
        The optimal height grid to minimize the interpolation error over
        the pressure.

    Raises:
        ValueError: If any of the following occur:
                * nb_points is not enough to ensure a good precision.
                * precision is not enough to ensure a good precision.

    """
    # Checkings
    check.check_type([nb_points, precision], (int, ))
    check.check_greaterthan(precision, 5000)
    check.check_greaterthan(nb_points, 100)

    # Variables
    precision_per_zone = []
    phi_per_zone = []
    heights_per_zone = []
    intervals = []
    I_list = []
    inverted = []
    inverted_concatenate = []

    # Zones where the functions are continuous
    zone_boundaries = [
        env_const.table_5[0][0],
        env_const.discontinuity_point_1,
        env_const.lower_bound_H,
        env_const.table_5[5][0]
    ]

    prev_boundary = zone_boundaries[0]

    # Operations on the zones
    for prev_zone, zone in zip(zone_boundaries[:-1], zone_boundaries[1:], strict=False):
        precision_per_zone.append(round(
            (zone - prev_zone) * precision \
            / (zone_boundaries[-1] - zone_boundaries[0])
            )
        )

    for boundary, precision_zone \
    in zip(zone_boundaries[1:], precision_per_zone, strict=False):
        # Computing the thin L' grid
        height_thinLprimegrid = np.linspace(prev_boundary, 
                                            boundary, 
                                            precision_zone)
        Lprime_thin_grid = _Lprime_thin_grid_pressure(height_thinLprimegrid)

        # Computing L"
        Lsecond_thin_grid = np.gradient(
                Lprime_thin_grid,
                height_thinLprimegrid
            )

        # Computing the weights
        weights = np.sqrt(np.maximum(np.abs(Lsecond_thin_grid), 1e-20))

        # Computing phi
        phi = integrate.cumulative_trapezoid(weights,
                                                height_thinLprimegrid,
                                                initial=0)

        # For the current zone
        phi_per_zone.append(phi)
        heights_per_zone.append(height_thinLprimegrid)

        # To prepare next zone
        prev_boundary = boundary

    # Number of interval
    I_sum = sum(phi[-1] for phi in phi_per_zone)
    for phi in phi_per_zone[:-1]:
        I_phi = phi[-1]

        # Saving data
        intervals.append(round((nb_points - 1) * I_phi / I_sum)
            )
        I_list.append(I_phi)

    # Adding the last element
    nb_points_left = sum(points for points in intervals)
    intervals.append((nb_points - 1) - nb_points_left)
    I_list.append(phi_per_zone[-1][-1])

    # Inverting
    for interval, I_element, phi, heights in \
    zip(intervals, I_list, phi_per_zone, heights_per_zone, strict=False):
        evenly_spaced = np.linspace(0, I_element, interval + 1)
        inverted.append(np.interp(evenly_spaced, phi, heights))

    # Concatenating the zones
    inverted_concatenate.append(inverted[0])
    for zone_inverted in inverted[1:]:
        inverted_concatenate.append(zone_inverted[1:])

    optimal_heights = np.concatenate(inverted_concatenate)

    return optimal_heights

def _pressure_grid(heights: np.ndarray) -> np.ndarray:
    """Compute exact pressure for grid of heights, corresponding to eq. 33c.
    
    It computes the pressure with the equation 33c of the US76 standard for
    the grid of heights passed as argument. 

    Args:
        heights: The grid of height at which to compute the pressure, in m.

    Returns:
        The grid of pressure at the specified heights, in Pa.
        [
            [height 1, pressure 1],
            [height 2, pressure 2],
            [height 3, pressure 3]
            ...
        ].
    """
    # Variables
    grid = []
    species = ["N2", "O2", "O", "He", "Ar", "H"]
    k = env_const.boltzman_k
    
    for height in heights:
        # Variables
        sum_number_densities = 0 
        T = temperature_us76(height)

        # Computations
        for specie in species:
            if specie == "N2":
                sum_number_densities += number_density_N2(height)
            elif specie == "H":
                if height >= env_const.lower_bound_H:
                    sum_number_densities += _number_density_H(height)
            else:
                sum_number_densities += _number_density(specie, height)
        pressure = sum_number_densities * k * T

        grid.append([height, pressure])

    return np.array(grid)

def _interpolate_pressure_1000km(
        height: int | float | np.number,
        grid: np.ndarray
        ) -> np.number:
    """Interpolate the pressure by using the pressure grid computed once.
    
    It uses the pre computed grid for pressure and interpolates
    it to get the pressure at the specified height. It assumes that
    the grid comes from the function _pressure_grid, which integrates 
    checkings ensuring no errors is made. Another grid coming from 
    elsewhere is not guaranteed to be correct and could lead to silent 
    errors.

    Args:
        height: The height at which the pressure is computed, in meter.
        grid: The pre computed grid of pressure in Pa.

    Returns:
        Pressure at the specified height, in Pa.

    """
    # Axes
    heights_grid = grid[:, 0]
    pressure_grid = np.log(grid[:, 1])

    return np.exp(np.interp(height, heights_grid, pressure_grid))

def pressure_us76(
        height: int | float | np.number
        ) -> int | float | np.number:
    """Compute the pressure for the US76 model.
    
    The US76 atmosphere is divided in two main parts for pressure,
    the first one goes from the surface to 86km of geometric height.
    The second part goes frome 86km to 1000km. It is sliced into 
    several layers with different formulas.
    This function is the result of a numerous ammount of functions working 
    together to computes pressure. All of them are to be assumed private. 
    For execution time reasons, checkings are only done in this function, 
    if the private functions are used individualy, their might be errors 
    because they doesn't check the validity of the arguments they received.

    Args:
        height: The height at which to compute the pressure.

    Returns:
        The pressure in Pa.

    Raises:
        TypeError: If height is of wrong type.
        ValueError: If height is not between 0 and 1000km included.
    """
    # Checkings
    check.check_type([height], (int, float, np.number))
    check.check_interval([height], [[0, 1000000]])

    # Pressure below 86km included
    if height <= 86000:
        pressure = _pressure_86km(height)

    # Pressure above 86km excluded
    else:
        pressure = _interpolate_pressure_1000km(
                            height, 
                            env_const.optimal_pressure_grid
                        )

    return pressure

# TODO: Renaming the priate functions, remoing the checkings for the concerned ones.