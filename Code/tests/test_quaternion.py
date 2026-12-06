#!/usr/bin/env python3
"""
Author: Adrien Delmas
Date: 06/12/2026
Description: Testing all quaternion operations implemented explicitly
"""

# Libraries
import numpy as np
import tools.quaternion as quat
import pytest

# --- Set of examples for testing ---
quaternion1 = [1, 2, 3, 4]
quaternion1_negative = [-1, -2, -3, -4]
quaternion2 = [5, 6, 7, 8]
quaternion3 = [78450.25, 452, 57452.1, 123]
quaternion4 = [78, 85446.25, 9744, 5214.3]
quaternion5 = [np.float64(4572.12), np.float32(754821.245875),
               np.float64(17.45826), np.float32(4875.524)]
quaternion6 = [45, 7, 86, True]

# =========================
#         ADDITION 
# =========================

def test_additionresult():
    """Test the result of the addition"""
    assert quat.quat_add(quaternion1, quaternion2) == [6, 8, 10, 12]
    assert quat.quat_add(quaternion2, quaternion1) == [6, 8, 10, 12]    # Commutativity
    assert quat.quat_add(quaternion1, [0, 0, 0, 0]) == quaternion1 
    assert quat.quat_add(quaternion1, quaternion1_negative) == [0, 0, 0, 0]      # Opposite
    assert quat.quat_add(quaternion3, quaternion4) == pytest.approx(
                                                        [78528.25, 85898.25, 
                                                        67196.1, 5337.3]
                                                    )
    assert quat.quat_add(quaternion4, quaternion5) == pytest.approx(
                                                        [4650.12, 840267.49588, 
                                                       9761.45826, 10089.824]
                                                    )

def test_additiontype():
    """Test the type condition"""
    with pytest.raises(TypeError):
        quat.quat_add(quaternion1, "test")

def test_additionlength():
    """Test the length condition"""
    with pytest.raises(ValueError):
        quat.quat_add(quaternion1, [0,1,2])

def test_additiontypevalues():
    """Test the type condtion on the values of the quaternion"""
    with pytest.raises(TypeError):
        quat.quat_add(quaternion1, quaternion6)