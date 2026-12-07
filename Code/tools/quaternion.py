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

def quat_mult(
        element1: int | float | np.number | list, 
        element2: int | float | np.number | list
        ) -> list:
    """Multiply a quaternion with a scalar or a quaternion"""
    result = [0,0,0,0]
    valid_type = (int, float, np.number)

    # Checking the type
    if not isinstance(element1, (valid_type, list)) \
    or not isinstance(element2, (valid_type, list)) \
    or isinstance(element1, bool) or isinstance(element2, bool):
        raise TypeError("This is not the correct type for a quaternion"
                        " or a scalar")

    # Checking if we have at least one quaternion
    if not (isinstance(element1, list) or isinstance(element2, list)):
        raise TypeError("No quaternion found in the multiplication")

    if isinstance(element1, list):
        # Checking the length for quaternion
        if len(element1) != 4 :
            raise ValueError("The quaternions aren't defined properly, "
                             "one or more term are missing")
        # Checking the values of the quaternion
        if not all(isinstance(x, valid_type) and not isinstance(x, bool) 
                                   for x in element1):
            raise TypeError("This is not the correct type for a value"
                            " of a quaternion")
    if isinstance(element2, list):
        # Checking the length for quaternions
        if len(element2) != 4 :
            raise ValueError("The quaternions aren't defined properly, "
                                "one or more term are missing")
        # Checking the values of the quaternion
        if not all(isinstance(x, valid_type) and not isinstance(x, bool) 
                           for x in element2):
            raise TypeError("This is not the correct type for a value"
                            " of a quaternion")
    
    # If we have only one scalar
    if isinstance(element1, valid_type):
        for index in range(4):
            result[index] = element1 * element2[index]
        return result
    elif isinstance(element2, valid_type):
        for index in range(4):
            result[index] = element2 * element1[index]
        return result

    # If we have two quaternions
    if isinstance(element1, list) and isinstance(element2, list):
        # If we develop the terms and group them we got those 4 lines
        result[0] = element1[0]*element2[3]   \
                    - element1[1]*element2[2] \
                    + element1[2]*element2[1] \
                    + element1[3]*element2[0]   # i term
        result[1] = element1[0]*element2[2]   \
                    + element1[1]*element2[3] \
                    - element1[2]*element2[0] \
                    + element1[3]*element2[1]   # j term
        result[2] = - element1[0]*element2[1] \
                    + element1[1]*element2[0] \
                    + element1[2]*element2[3] \
                    + element1[3]*element2[2]   # k term
        result[3] = - element1[0]*element2[0] \
                    - element1[1]*element2[1] \
                    - element1[2]*element2[2] \
                    + element1[3]*element2[3]   # scalar term
        return result