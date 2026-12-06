#!/usr/bin/env python3
"""
Author: Adrien Delmas
Date: 06/12/2026
Description: Quaternion operations. They are explicitly
             implemented in this project for educational purposes.
             This project complies with JPL conventions, as specified
             in the FRAMING.md document.
"""

# Library
import numpy as np

def quat_add(quaternion1: list, quaternion2: list) -> list:
    """Add two quaternions"""
    result = [0,0,0,0]
    valid_type = (int, float, np.number)

    # Checking the type
    if type(quaternion1) != list or type(quaternion2) != list:
        raise TypeError("This is not the correct type for a quaternion")

    # Checking the length
    if len(quaternion1) != 4 or len(quaternion2) != 4:
        raise ValueError("The quaternions aren't defined properly, "
                         "one or more term are missing")

    # Checking the values of the quaternions
    if not all(isinstance(x, valid_type) and not isinstance(x, bool) 
               for x in quaternion1 + quaternion2):
        raise TypeError("This is not the correct type for a value of a quaternion")

    for index in range (len(quaternion1)):
        result[index] = quaternion1[index] + quaternion2[index]

    return result