#!/usr/bin/env python3
"""Quaternion operations testing.

Author: Adrien Delmas
Date: 06/12/2026
Description: Testing all quaternion operations implemented explicitly.
"""

# Libraries
import numpy as np
import pytest

import tools.quaternion as quat

# --- Set of examples for testing ---
quaternion1 = [1, 2, 3, 4]
quaternion1_negative = [-1, -2, -3, -4]
quaternion2 = [5, 6, 7, 8]
quaternion3 = [78450.25, 452, 57452.1, 123]
quaternion4 = [78, 85446.25, 9744, 5214.3]
quaternion5 = [np.float64(4572.12), np.float32(754821.245875),
               np.float64(17.45826), np.float32(4875.524)]
quaternion6 = [45, 7, 86, True]
quaternion7 = [2, -1, 0, 3]
quaternion1_conjugate = [-1, -2, -3, 4]
quaternion8 = [1, 2, 2, 4]      # Norm = 5

# Basis quaternions [i, j, k, w]
unit_i = [1, 0, 0, 0]
unit_j = [0, 1, 0, 0]
unit_k = [0, 0, 1, 0]
unit_w = [0, 0, 0, 1]
minus_i = [-1, 0, 0, 0]
minus_j = [0, -1, 0, 0]
minus_k = [0, 0, -1, 0]
minus_w = [0, 0, 0, -1]

# =========================
#         ADDITION
# =========================

def test_additionresult():
    """Test the result of the addition."""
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
    """Test the type condition."""
    with pytest.raises(TypeError, match="type for a quaternion"):
        quat.quat_add(quaternion1, "test")

def test_additionlength():
    """Test the length condition."""
    with pytest.raises(ValueError, match="aren't defined properly"):
        quat.quat_add(quaternion1, [0,1,2])

def test_additiontypevalues():
    """Test the type condtion on the values of the quaternion."""
    with pytest.raises(TypeError, match="type for a value of a quaternion"):
        quat.quat_add(quaternion1, quaternion6)

# =========================
#      MULTIPLICATION
# =========================

@pytest.mark.parametrize(("left", "right", "expected"), [
    (unit_i, unit_i, minus_w),
    (unit_j, unit_j, minus_w),
    (unit_k, unit_k, minus_w),
    (unit_i, unit_j, minus_k),
    (unit_j, unit_i, unit_k),
    (unit_j, unit_k, minus_i),
    (unit_k, unit_j, unit_i),
    (unit_k, unit_i, minus_j),
    (unit_i, unit_k, unit_j),
])
def test_multiplicationbasis(left, right, expected):
    """Test the JPL multiplication table (ji = k)."""
    assert quat.quat_mult(left, right) == expected

def test_multiplicationresult():
    """Test the result of the product of two quaternions."""
    assert quat.quat_mult(quaternion1, quaternion2) == [32, 32, 56, -6]
    assert quat.quat_mult(quaternion2, quaternion1) == [24, 48, 48, -6]    # Not commutative
    assert quat.quat_mult(quaternion1, unit_w) == quaternion1              # Identity
    assert quat.quat_mult(unit_w, quaternion1) == quaternion1
    assert quat.quat_mult(quaternion1, [0, 0, 0, 0]) == [0, 0, 0, 0]
    assert quat.quat_mult(quaternion1, quaternion1_conjugate) == [0, 0, 0, 30]  # Squared norm

def test_multiplicationassociativity():
    """Test that (pq)r = p(qr)."""
    left = quat.quat_mult(quat.quat_mult(quaternion1, quaternion2), quaternion7)
    right = quat.quat_mult(quaternion1, quat.quat_mult(quaternion2, quaternion7))
    assert left == right

def test_multiplicationdistributivity():
    """Test that p(q + r) = pq + pr."""
    left = quat.quat_mult(quaternion1, quat.quat_add(quaternion2, quaternion7))
    right = quat.quat_add(quat.quat_mult(quaternion1, quaternion2),
                          quat.quat_mult(quaternion1, quaternion7))
    assert left == right

def test_multiplicationfloat():
    """Test the product with float and numpy values."""
    assert quat.quat_mult([0.5, 0.1, -0.2, 1.5], quaternion1) == pytest.approx(
                                                        [2.8, 5.1, 2.8, 5.9]
                                                    )
    assert quat.quat_mult([np.float64(value) for value in quaternion1],
                          quaternion2) == pytest.approx([32, 32, 56, -6])

@pytest.mark.parametrize(("scalar", "expected"), [
    (2, [2, 4, 6, 8]),
    (-1, [-1, -2, -3, -4]),
    (0, [0, 0, 0, 0]),
    (0.5, [0.5, 1.0, 1.5, 2.0]),
    (np.float64(2.5), [2.5, 5.0, 7.5, 10.0]),
    (np.int32(3), [3, 6, 9, 12]),
])
def test_multiplicationscalar(scalar, expected):
    """Test the product with a scalar, on both sides."""
    assert quat.quat_mult(scalar, quaternion1) == pytest.approx(expected)
    assert quat.quat_mult(quaternion1, scalar) == pytest.approx(expected)

def test_multiplicationnomutation():
    """Test that the inputs are not modified."""
    left = [1, 2, 3, 4]
    right = [5, 6, 7, 8]
    quat.quat_mult(left, right)
    quat.quat_mult(2, left)
    assert left == [1, 2, 3, 4]
    assert right == [5, 6, 7, 8]

@pytest.mark.parametrize(("element1", "element2"), [
    (quaternion1, "test"),
    ("test", quaternion1),
    (quaternion1, None),
    (quaternion1, (1, 2, 3, 4)),
    (quaternion1, True),
    (True, quaternion1),
    (2, 3),                         # No quaternion
])
def test_multiplicationtype(element1, element2):
    """Test the type condition."""
    with pytest.raises(TypeError, match="type for a quaternion or a scalar|No quaternion found"):
        quat.quat_mult(element1, element2)

@pytest.mark.parametrize(("element1", "element2"), [
    (quaternion1, [0, 1, 2]),
    ([0, 1, 2], quaternion1),
    (quaternion1, [0, 1, 2, 3, 4]),
    (quaternion1, []),
    (2, [0, 1, 2]),
    ([0, 1, 2], 2),
])
def test_multiplicationlength(element1, element2):
    """Test the length condition."""
    with pytest.raises(ValueError, match="aren't defined properly"):
        quat.quat_mult(element1, element2)

@pytest.mark.parametrize(("element1", "element2"), [
    (quaternion1, quaternion6),
    (quaternion6, quaternion1),
    (2, quaternion6),
    (quaternion1, [1, "2", 3, 4]),
    ([1, None, 3, 4], quaternion1),
])
def test_multiplicationtypevalues(element1, element2):
    """Test the type condition on the values of the quaternion."""
    with pytest.raises(TypeError, match="type for a value of a quaternion"):
        quat.quat_mult(element1, element2)

# =========================
#        CONJUGATE
# =========================

@pytest.mark.parametrize(("quaternion", "expected"), [
    (quaternion1, quaternion1_conjugate),
    (quaternion7, [-2, 1, 0, 3]),
    (quaternion3, [-78450.25, -452, -57452.1, 123]),
    (unit_i, minus_i),
    (unit_j, minus_j),
    (unit_k, minus_k),
    (unit_w, unit_w),
])
def test_conjugateresult(quaternion, expected):
    """Test that the vector part is negated and the scalar part is kept."""
    assert quat.quat_conj(quaternion) == expected

@pytest.mark.parametrize(("left", "right"), [
    (quaternion1, quaternion2),
    (quaternion2, quaternion7),
    (quaternion3, quaternion4),
    (unit_i, unit_j),
])
def test_conjugatereversesproduct(left, right):
    """Test that (pq)* = q*p*."""
    conjugate_of_product = quat.quat_conj(quat.quat_mult(left, right))
    reversed_product = quat.quat_mult(quat.quat_conj(right), quat.quat_conj(left))
    assert conjugate_of_product == pytest.approx(reversed_product)

@pytest.mark.parametrize("element", ["test", None, (1, 2, 3, 4), 2, True])
def test_conjugatetype(element):
    """Test the type condition."""
    with pytest.raises(TypeError, match="type for a quaternion"):
        quat.quat_conj(element)

@pytest.mark.parametrize("quaternion", [[], [0, 1, 2], [0, 1, 2, 3, 4]])
def test_conjugatelength(quaternion):
    """Test the length condition."""
    with pytest.raises(ValueError, match="aren't defined properly"):
        quat.quat_conj(quaternion)

@pytest.mark.parametrize("quaternion", [quaternion6, [1, "2", 3, 4], [1, None, 3, 4]])
def test_conjugatetypevalues(quaternion):
    """Test the type condition on the values of the quaternion."""
    with pytest.raises(TypeError, match="type for a value of a quaternion"):
        quat.quat_conj(quaternion)

# =========================
#           NORM
# =========================

@pytest.mark.parametrize(("quaternion", "expected"), [
    (quaternion8, 5),
    (quaternion1, np.sqrt(30)),
    (quaternion1_negative, np.sqrt(30)),
    (quaternion1_conjugate, np.sqrt(30)),
    ([0.5, -0.5, 0.5, -0.5], 1),
    ([0, 0, 0, 0], 0),
    (unit_i, 1),
    (unit_w, 1),
    (minus_k, 1),
])
def test_normresult(quaternion, expected):
    """Test the result of the norm."""
    assert quat.quat_norm(quaternion) == pytest.approx(expected)

@pytest.mark.parametrize("quaternion", [
    quaternion1, quaternion2, quaternion3, quaternion7, quaternion8
])
def test_normsquared(quaternion):
    """Test that q q* = [0, 0, 0, norm(q)^2]."""
    product = quat.quat_mult(quaternion, quat.quat_conj(quaternion))
    expected = [0, 0, 0, quat.quat_norm(quaternion) ** 2]
    assert product == pytest.approx(expected, abs=1e-6)    # abs: round-off around 0

@pytest.mark.parametrize(("left", "right"), [
    (quaternion1, quaternion2),
    (quaternion2, quaternion7),
    (quaternion3, quaternion4),
    (quaternion8, quaternion1),
    (unit_i, unit_j),
])
def test_normproduct(left, right):
    """Test that norm(pq) = norm(qp) = norm(p) norm(q)."""
    expected = quat.quat_norm(left) * quat.quat_norm(right)
    assert quat.quat_norm(quat.quat_mult(left, right)) == pytest.approx(expected)
    assert quat.quat_norm(quat.quat_mult(right, left)) == pytest.approx(expected)

@pytest.mark.parametrize("element", ["test", None, (1, 2, 3, 4), 2, True])
def test_normtype(element):
    """Test the type condition."""
    with pytest.raises(TypeError, match="type for a quaternion"):
        quat.quat_norm(element)

@pytest.mark.parametrize("quaternion", [[], [0, 1, 2], [0, 1, 2, 3, 4]])
def test_normlength(quaternion):
    """Test the length condition."""
    with pytest.raises(ValueError, match="aren't defined properly"):
        quat.quat_norm(quaternion)

@pytest.mark.parametrize("quaternion", [quaternion6, [1, "2", 3, 4], [1, None, 3, 4]])
def test_normtypevalues(quaternion):
    """Test the type condition on the values of the quaternion."""
    with pytest.raises(TypeError, match="type for a value of a quaternion"):
        quat.quat_norm(quaternion)

# =========================
#          INVERSE
# =========================

@pytest.mark.parametrize(("quaternion", "expected"), [
    (quaternion1, [-1 / 30, -2 / 30, -3 / 30, 4 / 30]),
    (quaternion8, [-0.04, -0.08, -0.08, 0.16]),
    ([0, 0, 0, 2], [0, 0, 0, 0.5]),
    ([0.5, 0.5, 0.5, 0.5], [-0.5, -0.5, -0.5, 0.5]),
    (unit_i, minus_i),
    (unit_j, minus_j),
    (unit_k, minus_k),
    (unit_w, unit_w),
])
def test_inverseresult(quaternion, expected):
    """Test that the inverse is q* / norm(q)^2."""
    assert quat.quat_inv(quaternion) == pytest.approx(expected)

def test_inversereturntype():
    """Test that the inverse is returned as a list, like the other operations."""
    assert isinstance(quat.quat_inv(quaternion1), list)

@pytest.mark.parametrize("quaternion", [
    quaternion1, quaternion2, quaternion3, quaternion7, quaternion8
])
def test_inverseidentity(quaternion):
    """Test that q q^-1 = q^-1 q = [0, 0, 0, 1]."""
    inverse = quat.quat_inv(quaternion)
    assert quat.quat_mult(quaternion, inverse) == pytest.approx(unit_w)
    assert quat.quat_mult(inverse, quaternion) == pytest.approx(unit_w)

@pytest.mark.parametrize("element", ["test", None, (1, 2, 3, 4), 2, True])
def test_inversetype(element):
    """Test the type condition."""
    with pytest.raises(TypeError, match="type for a quaternion"):
        quat.quat_inv(element)

@pytest.mark.parametrize("quaternion", [[], [0, 1, 2], [0, 1, 2, 3, 4]])
def test_inverselength(quaternion):
    """Test the length condition."""
    with pytest.raises(ValueError, match="aren't defined properly"):
        quat.quat_inv(quaternion)

@pytest.mark.parametrize("quaternion", [quaternion6, [1, "2", 3, 4], [1, None, 3, 4]])
def test_inversetypevalues(quaternion):
    """Test the type condition on the values of the quaternion."""
    with pytest.raises(TypeError, match="type for a value of a quaternion"):
        quat.quat_inv(quaternion)

@pytest.mark.parametrize("quaternion", [
    [0, 0, 0, 0],
    [0.0, -0.0, 0.0, 0.0],
    [np.float64(0), np.float32(0), np.int32(0), 0],
])
def test_inversezero(quaternion):
    """Test that a zero quaternion cannot be inverted."""
    with pytest.raises(ValueError, match="zero quaternion cannot be inverted"):
        quat.quat_inv(quaternion)
