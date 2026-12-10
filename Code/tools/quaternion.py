#!/usr/bin/env python3
"""Quaternion operations.

Author: Adrien Delmas
Date: 06/12/2026
Description: Quaternion operations. They are explicitly
             implemented in this project for educational purposes.
             This project complies with JPL conventions, as specified
             in the FRAMING.md document.
"""

# Library
import numpy as np

# =================================
#         CHECKING FUNCTIONS
# =================================

def _check_quaternion(*quaternions: list) -> None:
    """Check the length and the values of one or more quaternions."""
    valid_type = (int, float, np.number)

    # Checking the length
    if any(len(quaternion) != 4 for quaternion in quaternions):
        raise ValueError("The quaternions aren't defined properly, "
                         "one or more term are missing")

    # Checking the values of the quaternions
    if not all(isinstance(x, valid_type) and not isinstance(x, bool)
               for quaternion in quaternions for x in quaternion):
        raise TypeError("This is not the correct type for a value of a quaternion")

# =================================
#       OPERATIONS FUNCTIONS
# =================================

def quat_add(quaternion1: list, quaternion2: list) -> list:
    """Add two quaternions."""
    result = [0,0,0,0]

    # Checking the type
    if not isinstance(quaternion1, list) \
    or not isinstance(quaternion2, list):
        raise TypeError("This is not the correct type for a quaternion")

    # Checking the length and the values
    _check_quaternion(quaternion1, quaternion2)

    for index in range (len(quaternion1)):
        result[index] = quaternion1[index] + quaternion2[index]

    return result

def quat_mult(
        element1: int | float | np.number | list,
        element2: int | float | np.number | list
        ) -> list:
    """Multiply a quaternion with a scalar or a quaternion."""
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

    # Checking the length and the values of each quaternion
    if isinstance(element1, list):
        _check_quaternion(element1)
    if isinstance(element2, list):
        _check_quaternion(element2)

    # If we have only one scalar
    if isinstance(element1, valid_type):
        for index in range(4):
            result[index] = element1 * element2[index]
        return result
    elif isinstance(element2, valid_type):
        for index in range(4):
            result[index] = element2 * element1[index]
        return result

    # Else we have two quaternions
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

def quat_conj(quaternion: list) -> list:
    """Conjugate of the quaternion."""
    result = [0, 0, 0, 0]

    # Checking the type
    if not isinstance(quaternion, list):
        raise TypeError("This is not the correct type for a quaternion")

    # Checking the length and the values
    _check_quaternion(quaternion)

    for index in range(3):
        result[index] = quaternion[index] * -1  # -Im(quaternion)
    result[3] = quaternion[3]   # Re(quaternion)

    return result

def quat_norm(quaternion: list) -> int | float | np.number:
    """Norm of the quaternion."""
    # Checking the type
    if not isinstance(quaternion, list):
        raise TypeError("This is not the correct type for a quaternion")

    # Checking the length and the values
    _check_quaternion(quaternion)

    return np.sqrt(
        quaternion[0]**2
        + quaternion[1]**2
        + quaternion[2]**2
        + quaternion[3]**2
        )

def quat_inv(quaternion: list) -> list:
    """Inverse of a quaternion."""
    # Checking the type
    if not isinstance(quaternion, list):
        raise TypeError("This is not the correct type for a quaternion")

    # Checking the length and the values
    _check_quaternion(quaternion)

    # Checking if the quaternion is zero
    if quaternion == [0, 0, 0, 0]:
        raise ValueError("A zero quaternion cannot be inverted")

    return quat_mult(1 / quat_norm(quaternion)**2, quat_conj(quaternion))
