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