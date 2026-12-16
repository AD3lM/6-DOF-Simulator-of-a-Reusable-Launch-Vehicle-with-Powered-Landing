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

import dof_3.constants as env_const
import tools.checking as check

# =================================
#          US76 ATMOSPHERE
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

def molecular_scale_temperature(
        H: int | float | np.number
        ) -> int | float | np.number:
    """Compute the molecular scale temperature at a geopotential height.

    This is compliant with the US76 documentation, read it for more
    information. The molecular scale temperature for the seven layer
    have been pre computed in the constants.py file to save execution.
    This modelisation is for heights above the surface and below 86km
    (geometric height).

    Args:
        H: Geopotential altitude in meters.

    Returns:
        The molecular scale temperature at the designated geopotential
        height.

    Raises:
        ValueError: H is out of its interval.
        TypeError: If H is not an int, a float or a np.number.

    """
    # Checking
    check.check_type([H], (int, float, np.number))
    check.check_interval([H], [[0, altitude_conversion(86000, None)]])

    # Listing the keys of the constant dictionnary
    list_keys = list(env_const.geopotential_heights.keys())

    # Looping from the highest lower_bound to the lowest (len - 2)
    for index in range(len(env_const.geopotential_heights) - 2, -1, -1):
        # Matching the layer at which stands H
        lower_bound = list_keys[index]
        if lower_bound <= H:
            return env_const.molecular_scale_temperature[index] \
                + env_const.geopotential_heights[lower_bound] \
                * (H - lower_bound)
