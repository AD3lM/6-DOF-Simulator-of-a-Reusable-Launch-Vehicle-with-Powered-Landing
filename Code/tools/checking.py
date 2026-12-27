#!/usr/bin/env python3
"""Checking functions.

Author: Adrien Delmas
Date: 15/12/2026
Description: Functions used to tests all type of things inside the
             modelisation to ensure there is no mathematical or logical
             errors.
"""

# Library
import inspect
from collections.abc import Callable

import numpy as np


def check_len_list(lists: list, length: int):
    """Check the length of a list."""
    for element_list in lists:
        if len(element_list) != length:
            raise ValueError(f"The list {element_list} is not of correct"
                             f" length. Expected : {length}. "
                             f"Received : {len(element_list)}")

def check_type(elements: list, tuple_type: tuple):
    """Check the type."""
    for element in elements:
        if bool not in tuple_type and isinstance(element, bool):
            raise TypeError(f"The type is incorrect. "
                            f"Expected : {tuple_type}. "
                            f"Received : {type(element)}")
        if not isinstance(element, tuple_type):
            raise TypeError(f"The type is incorrect. "
                            f"Expected : {tuple_type}. "
                            f"Received : {type(element)}")

def check_type_of_lists(lists: list, tuple_type: tuple):
    """Check the type of elements of lists."""
    for element in lists:
        check_type(element, tuple_type)

def check_strict_positivity(elements: list):
    """Check the strict positivity of the element."""
    for element in elements:
        if element <= 0:
            raise ValueError(f'The element : "{element}" should be'
                             ' greater than zero')

def check_quaternion(*quaternions: list) -> None:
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

def check_slopes(
    function: Callable,
    t_n: int | float | np.number,
    y_n: int | float | np.number | np.ndarray
    ) -> None:
    """Cheking Type and Attribute errors for slopes of the K4 method."""
    valid_types_tn = (int, float, np.number)
    valid_types_yn = (int, float, np.number, np.ndarray)

    # Checking if this is a function
    if not callable(function):
        raise TypeError("This is not a function")

    # Checking if this is the right arguments type
    if not isinstance(t_n, valid_types_tn) \
    or not isinstance(y_n, valid_types_yn):
        raise TypeError("Arguments y_n and/or t_n are of invalid type")

    # Checking if the function needs exactly two arguments
    if len(inspect.signature(function).parameters) != 2:
        raise AttributeError("The function doesn't need exactly"
                                " two parameters")

def check_step(h: int | float | np.number) -> None:
    """Check that step is strictly positive and of the right type."""
    # Checking type
    if not isinstance(h, (int, float, np.number)):
        raise TypeError("The step is not of right type")

    # Checking positivity
    if h <= 0:
        raise ValueError("The step must be strictly positive")

def check_interval(elements: list, intervals: list) -> None:
    """Check if the element is within its interval."""
    for index in range(len(elements)):
        element = elements[index]
        interval = intervals[index]
        if element < interval[0] or element > interval[1] \
        or np.isnan(element):
            raise ValueError("The element value is out of its interval"
                             f" : {element} not in [{interval[0]}; "
                             f"{interval[1]}]. If not, then it is a nan")

def check_greaterthan(
        A: int | float | np.number, 
        B: int | float | np.number
        ) -> None:
    """Check if A is greater than B."""
    if B > A:
        raise ValueError(f"The element {A} is not greater or equalt to"
                         f" element {B}")

def check_notequalto(
        A: int | float | np.number, 
        B: int | float | np.number
        ) -> None:
    """Check if A not equal to B."""
    if A == B:
        raise ValueError(f"The element {A} is equal to element {B}")

def check_heights(heights: np.ndarray, interval: list) -> None:
    """Check if each height is in the interval and is greater than the 
    previous one."""
    # Variables
    index = 0
    previous_height = None
    lower_bound = interval[0]
    upper_bound = interval[1]

    if heights.size == 0:
        raise ValueError("The heights array is empty")

    # Checking for each height
    for height in heights:
        # Checking the type
        check_type([height], (np.integer, np.floating))
        check_isnan(height, index)

        # If this is not the first height
        if previous_height is not None:
            if height <= previous_height:
                raise ValueError(f"The height {height} is not greater than "
                                 f"the previous one {previous_height}")

        if height < lower_bound or upper_bound < height:
            raise ValueError(f"The height {height} is out of bound")
            
        previous_height = height
        index = index + 1

def check_isnan(element: np.number, index: int) -> None:
    """Check if the element is nan."""
    if np.isnan(element):
        raise ValueError(f"The element with index {index} is nan")

# def check_list_isnan(list_to_check: list) -> None:
#     """Check if a list contains nan element."""
#     index = 0
#     for element in list_to_check:
#         if not np.isfinite(element):
#             raise ValueError(f"The element with index {index} is not finite")
#         index = index + 1

# def check_array_dimension(array: np.ndarray, dimension: int) -> None:
#     """Check the dimension of an array."""
#     if len(np.shape(array)) != dimension:
#         raise TypeError("The array is the wrong dimension")

# def check_array_shape(array: np.ndarray, axis: int,size: int) -> None:
#     """Check the size of one axis."""
#     if np.shape(array)[axis] != size:
#         raise TypeError(f"The array is the wrong size {size} for axis "
#                         f"{axis}")

# def check_minimum_len_array(array: np.ndarray, length: int) -> None:
#     """Check if the array's length is greater or equal to the specified 
#     length."""
#     if len(array) < length:
#         raise TypeError(f"The array is of length {len(array)} when it should"
#                         f" be greater or equal to {length}")