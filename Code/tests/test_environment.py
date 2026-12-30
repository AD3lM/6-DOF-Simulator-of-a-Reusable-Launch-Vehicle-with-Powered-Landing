#!/usr/bin/env python3
"""Environment equations testing.

Author: Adrien Delmas
Date: 15/12/2026
Description: Testing all of the functions for the environment
             modelisation.
"""

# Libraries
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy import integrate, interpolate

import dof_3.constants as env_const
import dof_3.environment as env

# --- Set of examples for testing ---

# (Z geometric in m, P in Pa) read in the Table I of the US76 (pages 68 to
# 73), given in mb with five significant digits (1 mb = 100 Pa).
TABLE_I_PRESSURES_ABOVE_86_KM = [
    (86000.0, 0.37338),
    (90000.0, 0.18359),
    (95000.0, 0.075966),
    (100000.0, 0.032011),
    (105000.0, 0.014477),
    (150000.0, 4.5422e-4),
    (160000.0, 3.0395e-4),
    (170000.0, 2.1210e-4),
    (180000.0, 1.5271e-4),
    (230000.0, 3.9276e-5),
    (250000.0, 2.4767e-5),
    (350000.0, 3.4498e-6),
    (380000.0, 2.0384e-6),
    (500000.0, 3.0236e-7),
    (600000.0, 8.2130e-8),
    (900000.0, 1.0873e-8),
    (950000.0, 8.9816e-9),
    (1000000.0, 7.5138e-9),
]

P_LIMITS = [86000.0, 100000.0, 150000.0, 1000000.0]
P_NB_POINTS = 300
P_PRECISION = 5000
P_CACHE = {}

# Heights away from every kink of T' (91, 110 and 120 km), from the change
# of M (100 km) and from the appearance of H (150 km), by more than the
# step of the finite difference below.
LPRIME_PRESSURE_POINTS = [88000.0, 93000.0, 98000.0, 105000.0, 115000.0,
                          125000.0, 140000.0, 160000.0, 200000.0, 300000.0,
                          500000.0, 700000.0, 900000.0, 990000.0]
LPRIME_PRESSURE_STEP = 300.0  # m, half-width of the finite difference

# Heights crossing the three special points of the model, in ascending order.
LPRIME_PRESSURE_MIXED = [86000.0, 90000.0, 100000.0, 120000.0, 149000.0,
                         150000.0, 151000.0, 300000.0, 1.0e6]

SPECIES_PRESSURE = ["N2", "O2", "O", "He", "Ar", "H"]

R0 = 6356766.0  # m, effective Earth radius of the US76

# (Z geometric in m, H geopotential in m). Reference values from the
# US76 (layer limits and top of the model), rounded to the metre.
REFERENCE_POINTS = [
    (0.0, 0.0),
    (10000.0, 9984.0),
    (11019.0, 11000.0),
    (86000.0, 84852.0),
]

# Valid numeric types for the two arguments.
VALID_NUMBERS = [
    100.0,
    100,
    np.float64(100.0),
    np.float32(100.0),
    np.int64(100),
]

# Invalid types (bool is refused on purpose).
INVALID_TYPES = ["1000", [1000], (1000,), True, False, 1 + 2j, {"Z": 1}]

# Altitudes covering the whole range of the model.
ALTITUDES = [0.0, 1.0, 500.0, 5000.0, 11000.0, 32000.0, 86000.0, 1.0e6]

H_TOP = 84852.0  # m', top of the seventh layer

# (H in m', T_M in K) at the base of each layer and at the top (US76).
LAYER_BASES = [
    (0.0, 288.15),
    (11000.0, 216.65),
    (20000.0, 216.65),
    (32000.0, 228.65),
    (47000.0, 270.65),
    (51000.0, 270.65),
    (71000.0, 214.65),
    (H_TOP, 186.946),
]

# (H in m', T_M in K) inside each layer, computed by hand.
LAYER_INSIDE = [
    (5000.0, 255.65),    # 288.15 - 6.5 * 5
    (15000.0, 216.65),   # isothermal
    (25000.0, 221.65),   # 216.65 + 1.0 * 5
    (40000.0, 251.05),   # 228.65 + 2.8 * 8
    (49000.0, 270.65),   # isothermal
    (60000.0, 245.45),   # 270.65 - 2.8 * 9
    (80000.0, 196.65),   # 214.65 - 2.0 * 9
]

# (Z geometric in m, T in K) as tabulated in the US76 (Table I).
TABLE_TEMPERATURES = [
    (0.0, 288.150),
    (5000.0, 255.676),
    (10000.0, 223.252),
    (15000.0, 216.650),
    (25000.0, 221.552),
    (30000.0, 226.509),
    (40000.0, 250.350),
    (50000.0, 270.650),
    (60000.0, 247.021),
    (70000.0, 219.585),
    (80000.0, 198.639),
]

# Temperature gradient of each layer: (H_base, H_top, L in K/m').
LAYER_GRADIENTS = [
    (0.0, 11000.0, -0.0065),
    (11000.0, 20000.0, 0.0),
    (20000.0, 32000.0, 0.001),
    (32000.0, 47000.0, 0.0028),
    (47000.0, 51000.0, 0.0),
    (51000.0, 71000.0, -0.0028),
    (71000.0, H_TOP, -0.002),
]

T_ISOTHERMAL = 186.8673  # K, kinetic temperature from 86 to 91 km (US76)

# (Z geometric in m, T in K) as tabulated in the US76 above 91 km.
ELLIPSE_VALUES = [
    (91000.0, 186.867),
    (95000.0, 188.418),
    (100000.0, 195.081),
    (110000.0, 240.000),
]
GRADIENT_VALUES = [
    (110000.0, 240.0),
    (112000.0, 264.0),
    (115000.0, 300.0),
    (120000.0, 360.0),
]
EXPONENTIAL_VALUES = [
    (120000.0, 360.00),
    (150000.0, 634.39),
    (200000.0, 854.56),
    (300000.0, 976.01),
    (500000.0, 999.24),
    (1000000.0, 1000.00),
]

# (name of the function, lower limit, upper limit) of the layers in Z.
UPPER_LAYERS = [
    ("_isothermal_layer_temperature", 86000.0, 91000.0),
    ("_ellipse_layer_temperature", 91000.0, 110000.0),
    ("_positive_gradient_temperature", 110000.0, 120000.0),
    ("_exponential_temperature", 120000.0, 1000000.0),
]

# (H in m', P in Pa) at the base of each layer (US76).
PRESSURE_BASES = [
    (0.0, 101325.0),
    (11000.0, 22632.06),
    (20000.0, 5474.889),
    (32000.0, 868.0187),
    (47000.0, 110.9063),
    (51000.0, 66.93887),
    (71000.0, 3.956420),
]

# (Z geometric in m, P in Pa) as tabulated in the US76 (Table I).
TABLE_PRESSURES = [
    (0.0, 101325.0),
    (5000.0, 54048.0),
    (10000.0, 26500.0),
    (15000.0, 12111.0),
    (20000.0, 5529.3),
    (25000.0, 2549.2),
    (30000.0, 1197.0),
    (40000.0, 287.14),
    (50000.0, 79.779),
    (60000.0, 21.958),
    (70000.0, 5.2209),
    (80000.0, 1.0524),
    (86000.0, 0.37338),
]

# (name of the gradient function, lower limit, upper limit) in Z.
GRADIENT_FUNCTIONS = [
    ("_isothermal_layer_temperature_gradient", 86000.0, 91000.0),
    ("_ellipse_layer_temperature_gradient", 91000.0, 110000.0),
    ("_positive_gradient_temperature_gradient", 110000.0, 120000.0),
    ("_exponential_temperature_gradient", 120000.0, 1000000.0),
    ("_temperature_gradient", 86000.0, 1000000.0),
]

# (Z inside a layer, gradient function which has to be called).
GRADIENT_DISPATCH = [
    (88000.0, "_isothermal_layer_temperature_gradient"),
    (100000.0, "_ellipse_layer_temperature_gradient"),
    (115000.0, "_positive_gradient_temperature_gradient"),
    (500000.0, "_exponential_temperature_gradient"),
]

# Altitudes away from the boundaries, to derive the temperature.
GRADIENT_CHECK_POINTS = [
    88000.0, 95000.0, 100000.0, 105000.0, 109000.0, 115000.0,
    130000.0, 150000.0, 300000.0, 600000.0, 999000.0,
]

# (Z geometric in m, K in m²/s), equations 7a to 7c (Z in km in 7b), with
# K7 = 1.2e2 m²/s (US76, p. 4 and eq 7a).
EDDY_VALUES = [
    (86000.0, 120.0),
    (90000.0, 120.0),
    (95000.0, 120.0),
    (96000.0, 119.69962),
    (100000.0, 112.26084),
    (105000.0, 85.98376),
    (110000.0, 33.17437),
    (112000.0, 8.88077),
    (114000.0, 0.01146),
    (115000.0, 0.0),
    (120000.0, 0.0),
    (500000.0, 0.0),
    (999999.0, 0.0),
]

# (name of the function, lower limit, upper limit) of each K region in Z.
EDDY_FUNCTIONS = [
    ("_eddy_coeff_region_a", 86000.0, 95000.0),
    ("_eddy_coeff_region_b", 95000.0, 115000.0),
    ("_eddy_coeff_region_c", 115000.0, 1000000.0),
    ("_eddy_coeff_diff", 86000.0, 1000000.0),
]

# (Z geometric in m, n(N2) in m^-3) read in the Table VIII of the US76
# (pages 210 to 215), given with four significant digits.
TABLE_N2 = [
    (86000.0, 1.130e20),
    (87000.0, 9.456e19),
    (88000.0, 7.915e19),
    (90000.0, 5.547e19),
    (92000.0, 3.886e19),
    (95000.0, 2.268e19),
    (100000.0, 9.210e18),
    (105000.0, 3.883e18),
    (110000.0, 1.641e18),
    (115000.0, 7.254e17),
    (120000.0, 3.726e17),
    (130000.0, 1.326e17),
    (140000.0, 6.009e16),
    (150000.0, 3.124e16),
    (160000.0, 1.774e16),
    (170000.0, 1.070e16),
    (180000.0, 6.740e15),
    (190000.0, 4.385e15),
    (200000.0, 2.925e15),
    (250000.0, 4.826e14),
    (300000.0, 9.593e13),
    (400000.0, 4.669e12),
    (500000.0, 2.592e11),
    (600000.0, 1.575e10),
    (700000.0, 1.038e9),
    (800000.0, 7.377e7),
    (900000.0, 5.641e6),
    (1000000.0, 4.626e5),
]

# (lower bound, upper bound, step) of small N2 grids, in m. The heights
# given to the function are np.arange(lower, upper, step) and the upper
# bound.
# Heights of irregular N2 grids (steps of different lengths), in m.
IRREGULAR_GRIDS = [
    [86000.0, 86100.0, 86500.0, 87500.0, 88000.0],
    [90000.0, 95000.0, 99000.0, 100000.0, 101000.0, 110000.0, 130000.0],
]

# (lower bound, upper bound, step) of small N2 grids, in m. The heights
# given to the function are np.arange(lower, upper, step) and the upper
# bound.
GRID_CASES = [
    (86000, 88000, 500),      # the step divides the interval
    (86000, 88000, 700),      # the last step is shorter
    (90000, 90500, 100),      # integer bounds, not at the bottom
    (99000.0, 101000.0, 500.0),  # float bounds, across 100 km
    (86000, 86500, 1000),     # a step larger than the interval
]

# Number densities at 86 km, Table 9 of the US76 (m^-3).
TABLE_9_AT_86_KM = {
    "N2": 1.129794e20,
    "O": 8.6e16,
    "O2": 3.030898e19,
    "Ar": 1.351400e18,
    # Table 9 prints 10^10, a typo: the Table VIII gives 7.582e14 at 86 km.
    "He": 7.5817e14,
}
N2_AT_86_KM = TABLE_9_AT_86_KM["N2"]

# Molecular weight (kg/kmol) and fractional volume of the dry air at sea
# level, Table 3 of the US76: "specie": (M, F).
TABLE_3_AIR = {
    "N2": (28.0134, 0.78084),
    "O2": (31.9988, 0.209476),
    "Ar": (39.948, 0.00934),
    "CO2": (44.00995, 0.000314),
    "Ne": (20.183, 0.00001818),
    "He": (4.0026, 0.00000524),
    "Kr": (83.80, 0.00000114),
    "Xe": (131.30, 0.000000087),
    "CH4": (16.04303, 0.000002),
    "H2": (2.01594, 0.0000005),
}
M_SEA_LEVEL = 28.9644  # kg/kmol, mean molecular weight M0 (US76, 1.2.4)

# Molecular diffusion (US76, eq 8 and table 6): D = a / n * (T / 273.15)^b
# with a in m^-1 s^-1 and n the number density of the gas the species
# diffuses through. "Specie": (a_i, b_i).
TABLE_6_DIFFUSION = {
    "O": (6.986e20, 0.750),
    "O2": (4.863e20, 0.750),
    "Ar": (4.487e20, 0.870),
    "He": (1.700e21, 0.691),
}
ICE_POINT = 273.15  # K, the reference temperature of eq 8

# Eq 36 of the US76 for O and O2 (alpha_i = 0, table 6). Mi of O2 is in the
# table 3; the one of atomic oxygen is not in the standard: it is the
# atomic weight used by the project.
R_STAR = 8314.32  # N m / (kmol K), table 2
G_ZERO = 9.80665  # m/s², table 2
F_SPECIES_MASSES = {"O": 15.999, "O2": 31.9988}  # kg/kmol
F_SPECIES = list(F_SPECIES_MASSES)

# (Z geometric in m, n(O) in m^-3, n(O2) in m^-3) read in the Table VIII of
# the US76 (pages 210 to 215), given with four significant digits.
TABLE_VIII_O_O2 = [
    (86500.0, 9.939e16, 2.772e19),
    (87000.0, 1.147e17, 2.535e19),
    (88000.0, 1.513e17, 2.120e19),
    (89000.0, 1.952e17, 1.772e19),
    (90000.0, 2.443e17, 1.479e19),
    (95000.0, 4.365e17, 5.830e18),
    (100000.0, 4.298e17, 2.151e18),
    (110000.0, 2.303e17, 2.621e17),
    (120000.0, 9.275e16, 4.395e16),
    (130000.0, 4.625e16, 1.375e16),
    (140000.0, 2.729e16, 5.702e15),
    (150000.0, 1.780e16, 2.750e15),
    (160000.0, 1.238e16, 1.460e15),
    (170000.0, 8.996e15, 8.277e14),
    (180000.0, 6.747e15, 4.921e14),
    (190000.0, 5.181e15, 3.031e14),
    (200000.0, 4.050e15, 1.918e14),
    (250000.0, 1.388e15, 2.482e13),
    (300000.0, 5.433e14, 3.942e12),
    (350000.0, 2.249e14, 6.850e11),
    (400000.0, 9.584e13, 1.252e11),
    (450000.0, 4.164e13, 2.368e10),
    (500000.0, 1.836e13, 4.607e9),
    (600000.0, 3.707e12, 1.880e8),
    (700000.0, 7.840e11, 8.410e6),
    (800000.0, 1.732e11, 4.105e5),
    (900000.0, 3.989e10, 2.177e4),
    (1000000.0, 9.562e9, 1.251e3),
]

# Heights where the function L = ln(n) of a specie is not smooth (the
# nodes of an optimal grid must sit there): 100 km for M (all the species),
# and 97 km where the second term of the equation 37 stops (O only).
ZONE_LIMITS = {
    "O": [86000, 97000, 100000, 1000000],
    "O2": [86000, 100000, 1000000],
}

# (Z geometric in m, n(Ar) in m^-3, n(He) in m^-3) read in the Table VIII of
# the US76 (pages 210 to 215), given with four significant digits.
TABLE_VIII_AR_HE = [
    (86500.0, 1.236e18, 6.976e14),
    (87000.0, 1.130e18, 6.422e14),
    (88000.0, 9.437e17, 5.453e14),
    (89000.0, 7.880e17, 4.647e14),
    (90000.0, 6.574e17, 3.976e14),
    (95000.0, 2.583e17, 1.973e14),
    (100000.0, 9.501e16, 1.133e14),
    (105000.0, 3.299e16, 7.633e13),
    (110000.0, 1.046e16, 5.821e13),
    (120000.0, 1.366e15, 3.888e13),
    (130000.0, 3.458e14, 2.972e13),
    (140000.0, 1.205e14, 2.449e13),
    (150000.0, 5.000e13, 2.106e13),
    (160000.0, 2.321e13, 1.861e13),
    (170000.0, 1.163e13, 1.676e13),
    (180000.0, 6.162e12, 1.530e13),
    (190000.0, 3.401e12, 1.410e13),
    (200000.0, 1.938e12, 1.310e13),
    (250000.0, 1.546e11, 9.690e12),
    (300000.0, 1.568e10, 7.566e12),
    (350000.0, 1.771e9, 6.038e12),
    (400000.0, 2.124e8, 4.868e12),
    (450000.0, 2.658e7, 3.948e12),
    (500000.0, 3.445e6, 3.215e12),
    (600000.0, 6.351e4, 2.154e12),
    (700000.0, 1.313e3, 1.461e12),
    (800000.0, 3.027e1, 1.001e12),
    (900000.0, 7.742e-1, 6.933e11),
    (1000000.0, 2.188e-2, 4.850e11),
]

# (Z geometric in m, n(H) in m^-3) read in the Table VIII of the US76
# (pages 210 to 215), given with four significant digits. H exists from 150
# to 1000 km only.
TABLE_VIII_H = [
    (150000.0, 3.767e11), (160000.0, 2.911e11), (170000.0, 2.386e11),
    (180000.0, 2.041e11), (190000.0, 1.802e11), (200000.0, 1.630e11),
    (210000.0, 1.501e11), (220000.0, 1.402e11), (230000.0, 1.324e11),
    (240000.0, 1.261e11), (250000.0, 1.210e11), (260000.0, 1.167e11),
    (270000.0, 1.131e11), (280000.0, 1.100e11), (290000.0, 1.073e11),
    (300000.0, 1.049e11), (320000.0, 1.008e11), (340000.0, 9.741e10),
    (360000.0, 9.450e10), (380000.0, 9.193e10), (400000.0, 8.960e10),
    (420000.0, 8.745e10), (440000.0, 8.544e10), (460000.0, 8.354e10),
    (480000.0, 8.173e10), (500000.0, 8.000e10), (520000.0, 7.838e10),
    (550000.0, 7.602e10), (600000.0, 7.231e10), (650000.0, 6.883e10),
    (700000.0, 6.556e10), (750000.0, 6.249e10), (800000.0, 5.961e10),
    (850000.0, 5.690e10), (900000.0, 5.434e10), (950000.0, 5.194e10),
    (1000000.0, 4.967e10),
]

# (Z geometric in m, T in K, n(N2) in m^-3) at heights where both the
# temperature (table 5 and Table VIII) and N2 (Table VIII) are tabulated.
DIFFUSION_POINTS = [
    (86000.0, 186.8673, 1.129794e20),
    (95000.0, 188.418, 2.268e19),
    (100000.0, 195.081, 9.210e18),
    (110000.0, 240.000, 1.641e18),
    (115000.0, 300.00, 7.254e17),
    (120000.0, 360.00, 3.726e17),
    (150000.0, 634.39, 3.124e16),
    (200000.0, 854.56, 2.925e15),
    (300000.0, 976.01, 9.593e13),
    (500000.0, 999.24, 2.592e11),
    (1000000.0, 1000.00, 4.626e5),
]

# (Z geometric in m, g in m/s²) as tabulated in the US76.
TABLE_GRAVITY = [
    (0.0, 9.80665),
    (10000.0, 9.7759),
    (50000.0, 9.6542),
    (86000.0, 9.5466),
    (100000.0, 9.5052),
    (200000.0, 9.2175),
    (500000.0, 8.4286),
    (1000000.0, 7.3218),
]

# _nb_dens_profile_adj
# Coefficients [Qi, qi, Ui, ui, Wi, wi] read directly from the project's
# own table_7 (constants.py), not from a local copy: this way, a units
# or typo regression in table_7 (such as a wrong Ui) is actually caught
# by the tests below, instead of being silently missed.
TABLE_7_O = env.env_const.table_7["O"]
TABLE_7_O2 = env.env_const.table_7["O2"]
TABLE_7_AR = env.env_const.table_7["Ar"]
TABLE_7_HE = env.env_const.table_7["He"]

# Height, in m, above which qi is defined to be zero for atomic oxygen
# (US76, p. 5, Table 7 footnote: "applies only for 86 <= Z <= 97 km").
O_QI_CUTOFF = 97000.0

# (height in m, expected value) for atomic oxygen with both terms
# active (86 <= Z <= 97 km), computed directly from eq (37).
TABLE_7_O_VALUES = [
    (86000.0, -4.6476026565455677e-4),
    (90000.0, -3.7954625657819134e-4),
    (95000.0, -2.024396911991376e-4),
    (97000.0, -1.6319106255205214e-4),
]

# (height in m, expected value) for atomic oxygen above 97 km: qi is
# zero there, so only the first term of eq (37) remains.
TABLE_7_O_ABOVE_CUTOFF_VALUES = [
    (97000.0001, -1.631910612359096e-4),
    (100000.0, -1.236689436869097e-4),
    (150000.0, -1.654981004902411e-12),
]

# (specie coefficients, height in m, expected value): species for
# which the second term of eq (37) is always zero (qi = 0 in table 7).
NO_SECOND_TERM_VALUES = [
    (TABLE_7_O2, 90000.0, 2.174311891781355e-06),
    (TABLE_7_O2, 150000.0, 1.8220936770579477e-13),
    (TABLE_7_AR, 90000.0, 1.5014236558970901e-06),
    (TABLE_7_AR, 150000.0, 1.2582070494743983e-13),
    (TABLE_7_HE, 90000.0, -3.7675624443437635e-06),
    (TABLE_7_HE, 150000.0, -1.2716416746376584e-79),
]

# =========================
#         CONVERSION
# =========================

def test_geometric_to_geopotential_reference_values():
    """H(Z) matches the reference values within the table rounding."""
    for z, h in REFERENCE_POINTS:
        assert env.altitude_conversion(Z=z, H=None) == pytest.approx(
            h, abs=1.0)


def test_geopotential_to_geometric_reference_values():
    """Z(H) matches the reference values within the table rounding."""
    for z, h in REFERENCE_POINTS:
        assert env.altitude_conversion(Z=None, H=h) == pytest.approx(
            z, abs=1.0)


def test_formula_geometric_to_geopotential():
    """H = r0 * Z / (r0 + Z) is respected exactly."""
    z = 25000.0
    assert env.altitude_conversion(Z=z, H=None) == pytest.approx(
        R0 * z / (R0 + z), rel=1e-12)


def test_formula_geopotential_to_geometric():
    """Z = r0 * H / (r0 - H) is respected exactly."""
    h = 25000.0
    assert env.altitude_conversion(Z=None, H=h) == pytest.approx(
        R0 * h / (R0 - h), rel=1e-12)


def test_zero_is_a_fixed_point():
    """Sea level is the same in both altitude systems."""
    assert env.altitude_conversion(Z=0, H=None) == 0
    assert env.altitude_conversion(Z=None, H=0) == 0


@pytest.mark.parametrize("altitude", ALTITUDES)
def test_round_trip_geometric_first(altitude):
    """Z -> H -> Z gives back the initial value."""
    h = env.altitude_conversion(Z=altitude, H=None)
    assert env.altitude_conversion(Z=None, H=h) == pytest.approx(
        altitude, rel=1e-9)


@pytest.mark.parametrize("altitude", ALTITUDES[:-1])
def test_round_trip_geopotential_first(altitude):
    """H -> Z -> H gives back the initial value."""
    z = env.altitude_conversion(Z=None, H=altitude)
    assert env.altitude_conversion(Z=z, H=None) == pytest.approx(
        altitude, rel=1e-9)


def test_geopotential_is_below_geometric():
    """H < Z for any positive altitude."""
    for z in ALTITUDES[1:]:
        assert env.altitude_conversion(Z=z, H=None) < z


def test_geopotential_is_increasing():
    """The conversion H(Z) is strictly increasing."""
    h_values = [env.altitude_conversion(Z=z, H=None) for z in ALTITUDES]
    assert all(a < b for a, b in zip(h_values, h_values[1:], strict=False))


def test_small_altitude_difference():
    """Near the ground, H and Z differ by about Z^2 / r0."""
    z = 100.0
    assert z - env.altitude_conversion(Z=z, H=None) == pytest.approx(
        z**2 / R0, rel=1e-2)


def test_difference_at_86_km():
    """At 86 km the geometric and geopotential altitudes differ by 1.15 km."""
    h = env.altitude_conversion(Z=86000.0, H=None)
    assert 86000.0 - h == pytest.approx(1148.0, abs=1.0)


@pytest.mark.parametrize("value", VALID_NUMBERS)
def test_accepted_number_types(value):
    """int, float and numpy numbers are accepted for both arguments."""
    assert np.isfinite(env.altitude_conversion(Z=value, H=None))
    assert np.isfinite(env.altitude_conversion(Z=None, H=value))


def test_int_and_float_give_same_result():
    """The type of a number does not change the result."""
    assert env.altitude_conversion(Z=1000, H=None) == pytest.approx(
        env.altitude_conversion(Z=1000.0, H=None), rel=1e-12)


def test_returns_a_number():
    """The result is a real number, not None nor an array."""
    result = env.altitude_conversion(Z=1000.0, H=None)
    assert isinstance(result, (float, np.floating))


def test_upper_limit_of_geopotential_is_accepted():
    """H = r0 - 0.001 is the last accepted value."""
    assert np.isfinite(env.altitude_conversion(Z=None, H=R0 - 0.001))


def test_large_geometric_height_is_accepted():
    """No upper bound on Z, and H stays below r0."""
    h = env.altitude_conversion(Z=1.0e12, H=None)
    assert 0 < h < R0


def test_inputs_are_not_modified():
    """Calling the function does not alter its arguments or constants."""
    r0_before = env.env_const.ro
    z = 1234.5
    env.altitude_conversion(Z=z, H=None)
    assert z == 1234.5
    assert env.env_const.ro == r0_before

def test_both_none_raises():
    """No altitude given: the direction is undefined."""
    with pytest.raises(ValueError, match="both"):
        env.altitude_conversion(Z=None, H=None)


@pytest.mark.parametrize(("z", "h"), [(1000.0, 1000.0), (0, 0), (5.0, 7)])
def test_both_numbers_raises(z, h):
    """Both altitudes given: the direction is undefined."""
    with pytest.raises(ValueError, match="both"):
        env.altitude_conversion(Z=z, H=h)


@pytest.mark.parametrize("bad", INVALID_TYPES)
def test_wrong_type_geometric_raises(bad):
    """Z of a wrong type raises a TypeError."""
    with pytest.raises(TypeError):
        env.altitude_conversion(Z=bad, H=None)


@pytest.mark.parametrize("bad", INVALID_TYPES)
def test_wrong_type_geopotential_raises(bad):
    """H of a wrong type raises a TypeError."""
    with pytest.raises(TypeError):
        env.altitude_conversion(Z=None, H=bad)


@pytest.mark.parametrize("bad", INVALID_TYPES)
def test_wrong_type_on_the_unused_argument_raises(bad):
    """The type is checked on both arguments, even the one to be ignored."""
    with pytest.raises(TypeError):
        env.altitude_conversion(Z=1000.0, H=bad)


@pytest.mark.parametrize("negative", [-1.0, -1, -1e-9, -1000.0, -R0])
def test_negative_geometric_raises(negative):
    """A negative geometric height is out of interval."""
    with pytest.raises(ValueError, match="interval"):
        env.altitude_conversion(Z=negative, H=None)


@pytest.mark.parametrize("negative", [-1.0, -1, -1e-9, -1000.0])
def test_negative_geopotential_raises(negative):
    """A negative geopotential altitude is out of interval."""
    with pytest.raises(ValueError, match="interval"):
        env.altitude_conversion(Z=None, H=negative)


@pytest.mark.parametrize("too_high", [R0, R0 - 0.0001, R0 + 1.0, 2 * R0, 1e9])
def test_geopotential_too_high_raises(too_high):
    """H >= r0 would divide by zero or give a negative height."""
    with pytest.raises(ValueError, match="interval"):
        env.altitude_conversion(Z=None, H=too_high)


NAN_VALUES = [float("nan"), np.nan, np.float32("nan"), np.float64("nan")]


@pytest.mark.parametrize("nan", NAN_VALUES)
def test_nan_geometric_raises(nan):
    """A nan geometric height is refused."""
    with pytest.raises(ValueError, match="nan"):
        env.altitude_conversion(Z=nan, H=None)


@pytest.mark.parametrize("nan", NAN_VALUES)
def test_nan_geopotential_raises(nan):
    """A nan geopotential altitude is refused."""
    with pytest.raises(ValueError, match="nan"):
        env.altitude_conversion(Z=None, H=nan)


def test_error_message_gives_the_value():
    """The interval error shows the faulty value."""
    with pytest.raises(ValueError, match="-5"):
        env.altitude_conversion(Z=-5.0, H=None)


# =========================
#   TEMPERATURE (0 - 86km)
# =========================

def to_z(h):
    """Geometric height matching a geopotential altitude."""
    return env.altitude_conversion(Z=None, H=h)


@pytest.mark.parametrize(("h", "expected"), LAYER_BASES)
def test_temperature_at_layer_bases(h, expected):
    """T_M at each layer boundary and at the top of the model."""
    assert env._molecular_scale_temperature(to_z(h)) == pytest.approx(
        expected, abs=1e-3)


@pytest.mark.parametrize(("h", "expected"), LAYER_INSIDE)
def test_temperature_inside_layers(h, expected):
    """T_M in the middle of each layer."""
    assert env._molecular_scale_temperature(to_z(h)) == pytest.approx(
        expected, abs=1e-9)


@pytest.mark.parametrize(("z", "expected"), TABLE_TEMPERATURES)
def test_temperature_against_us76_table(z, expected):
    """T_M matches Table I, as T is equal to T_M below 80 km."""
    assert env._molecular_scale_temperature(z) == pytest.approx(
        expected, abs=1e-3)


def test_temperature_at_86_km_geometric():
    """The top of the model, Z = 86 km, is accepted."""
    assert env._molecular_scale_temperature(86000.0) == pytest.approx(
        186.946, abs=1e-3)


@pytest.mark.parametrize("h", [base for base, _ in LAYER_BASES[1:-1]])
def test_temperature_is_continuous(h):
    """No jump when going from one layer to the next."""
    below = env._molecular_scale_temperature(to_z(h - 1e-6))
    above = env._molecular_scale_temperature(to_z(h + 1e-6))
    assert below == pytest.approx(above, abs=1e-6)


@pytest.mark.parametrize(("base", "top", "gradient"), LAYER_GRADIENTS)
def test_temperature_gradient(base, top, gradient):
    """The slope with respect to H is the one of the US76."""
    low = base + 0.25 * (top - base)
    high = base + 0.75 * (top - base)
    slope = (env._molecular_scale_temperature(to_z(high))
             - env._molecular_scale_temperature(to_z(low))) / (high - low)
    assert slope == pytest.approx(gradient, abs=1e-11)


def test_temperature_range_on_the_whole_model():
    """T_M stays between the top value and the ground value."""
    for z in np.linspace(0.0, 86000.0, 2000):
        assert 186.9 < env._molecular_scale_temperature(z) <= 288.15


@pytest.mark.parametrize("value", VALID_NUMBERS)
def test_temperature_accepted_number_types(value):
    """int, float and numpy numbers are accepted."""
    h = R0 * 100.0 / (R0 + 100.0)
    assert env._molecular_scale_temperature(value) == pytest.approx(
        288.15 - 0.0065 * h, abs=1e-6)


def test_temperature_constants_are_not_modified():
    """Calling the function does not alter the constant tables."""
    gradients = dict(env.env_const.geopotential_heights)
    bases = list(env.env_const.molecular_scale_temperature)
    env._molecular_scale_temperature(40000.0)
    assert env.env_const.geopotential_heights == gradients
    assert env.env_const.molecular_scale_temperature == bases


@pytest.mark.parametrize("bad", [*INVALID_TYPES, None, np.array([1.0])])
def test_temperature_wrong_type_raises(bad):
    """Only a single real number is accepted."""
    with pytest.raises(TypeError):
        env._molecular_scale_temperature(bad)


@pytest.mark.parametrize(
    "outside", [-1000.0, -1.0, -1e-9, 86000.1, 1e9, np.inf])
def test_temperature_out_of_interval_raises(outside):
    """Below the sea level or above the top of the model."""
    with pytest.raises(ValueError, match="interval"):
        env._molecular_scale_temperature(outside)


@pytest.mark.parametrize("nan", NAN_VALUES)
def test_temperature_nan_raises(nan):
    """A nan altitude is refused."""
    with pytest.raises(ValueError, match="nan"):
        env._molecular_scale_temperature(nan)


# =========================
#   TEMPERATURE (86 - 91km)
# =========================

@pytest.mark.parametrize("z", [86000.0, 88000.0, 91000.0])
def test_isothermal_temperature_value(z):
    """T7 matches the US76 value in the whole layer."""
    assert env._isothermal_layer_temperature(z) == pytest.approx(
        T_ISOTHERMAL, abs=1e-4)


def test_isothermal_temperature_is_kinetic():
    """T is below the molecular scale temperature, as M < M0."""
    t_molecular = env.env_const.molecular_scale_temperature[-1]
    assert env._isothermal_layer_temperature(88000.0) < t_molecular


def test_isothermal_temperature_returns_a_float():
    """The result is a single number."""
    assert isinstance(env._isothermal_layer_temperature(88000.0), float)


# =========================
#   TEMPERATURE (91 - 110km)
# =========================

@pytest.mark.parametrize(("z", "expected"), ELLIPSE_VALUES)
def test_ellipse_temperature_us76_values(z, expected):
    """The elliptical profile matches the US76 table."""
    assert env._ellipse_layer_temperature(z) == pytest.approx(
        expected, abs=1e-3)


def test_ellipse_temperature_is_increasing():
    """T rises with the altitude in this layer."""
    values = [env._ellipse_layer_temperature(z)
              for z in np.linspace(91000.0, 110000.0, 200)]
    assert all(a < b for a, b in zip(values, values[1:], strict=False))


@pytest.mark.parametrize(
    ("z", "gradient", "tolerance"),
    [(91001.0, 0.0, 1e-5), (109999.0, 0.012, 1e-5)],
)
def test_ellipse_temperature_end_slopes(z, gradient, tolerance):
    """The slope is zero at the bottom and 12 K/km at the top."""
    step = 0.5
    slope = (env._ellipse_layer_temperature(z + step)
             - env._ellipse_layer_temperature(z - step)) / (2 * step)
    assert slope == pytest.approx(gradient, abs=tolerance)


# =========================
#   TEMPERATURE (110 - 120km)
# =========================

@pytest.mark.parametrize(("z", "expected"), GRADIENT_VALUES)
def test_positive_gradient_temperature_values(z, expected):
    """T = 240 K + 12 K/km above 110 km."""
    assert env._positive_gradient_temperature(z) == pytest.approx(
        expected, abs=1e-9)


def test_positive_gradient_temperature_slope():
    """The gradient is constant and equal to 12 K/km."""
    z = np.linspace(110000.0, 120000.0, 50)
    values = [env._positive_gradient_temperature(value) for value in z]
    assert np.diff(values) / np.diff(z) == pytest.approx(0.012, abs=1e-12)


# =========================
#   TEMPERATURE (120 - 1000km)
# =========================

@pytest.mark.parametrize(("z", "expected"), EXPONENTIAL_VALUES)
def test_exponential_temperature_us76_values(z, expected):
    """The exponential profile matches the US76 table."""
    assert env._exponential_temperature(z) == pytest.approx(
        expected, abs=1e-2)


def test_exponential_temperature_initial_slope():
    """The profile starts with the 12 K/km gradient of the layer below."""
    step = 1.0
    slope = (env._exponential_temperature(120000.0 + step)
             - env._exponential_temperature(120000.0)) / step
    assert slope == pytest.approx(0.012, rel=1e-3)


def test_exponential_temperature_is_increasing_and_bounded():
    """T rises and never exceeds the exospheric temperature."""
    values = [env._exponential_temperature(z)
              for z in np.linspace(120000.0, 1000000.0, 500)]
    assert all(a < b for a, b in zip(values, values[1:], strict=False))
    assert max(values) < env.env_const.T_inf


# --- Checkings of the layers above 86 km ---

@pytest.mark.parametrize(("name", "low", "high"), UPPER_LAYERS)
def test_upper_layers_accepted_number_types(name, low, high):
    """int, float and numpy numbers give the same result."""
    function = getattr(env, name)
    middle = (low + high) / 2
    expected = function(middle)
    for value in (int(middle), np.float64(middle), np.float32(middle),
                  np.int64(middle)):
        assert function(value) == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize(("name", "low", "high"), UPPER_LAYERS)
def test_upper_layers_out_of_interval_raises(name, low, high):
    """An altitude outside of the layer is refused."""
    function = getattr(env, name)
    for outside in (-1.0, 0.0, low - 0.1, high + 0.1, np.inf):
        with pytest.raises(ValueError, match="interval"):
            function(outside)


@pytest.mark.parametrize(("name", "low", "high"), UPPER_LAYERS)
@pytest.mark.parametrize("nan", NAN_VALUES)
def test_upper_layers_nan_raises(name, low, high, nan):
    """A nan altitude is refused."""
    with pytest.raises(ValueError, match="nan"):
        getattr(env, name)(nan)


@pytest.mark.parametrize(("name", "low", "high"), UPPER_LAYERS)
@pytest.mark.parametrize("bad", [*INVALID_TYPES, None, np.array([1.0])])
def test_upper_layers_wrong_type_raises(name, low, high, bad):
    """Only a single real number is accepted."""
    with pytest.raises(TypeError):
        getattr(env, name)(bad)

# =========================
#   TEMPERATURE (0 - 1000km)
# =========================

# (Z geometric in m, T in K) on the whole model.
US76_VALUES = [
    *TABLE_TEMPERATURES,
    (86000.001, T_ISOTHERMAL),
    (88000.0, T_ISOTHERMAL),
    *ELLIPSE_VALUES[1:],
    *GRADIENT_VALUES[1:],
    *EXPONENTIAL_VALUES[1:],
]

# (Z inside a layer, function which has to be called).
DISPATCH = [
    (40000.0, "_molecular_scale_temperature"),
    (88000.0, "_isothermal_layer_temperature"),
    (100000.0, "_ellipse_layer_temperature"),
    (115000.0, "_positive_gradient_temperature"),
    (500000.0, "_exponential_temperature"),
]


@pytest.mark.parametrize(("z", "expected"), US76_VALUES)
def test_us76_temperature_values(z, expected):
    """The temperature matches the US76 on the whole model."""
    assert env.temperature_us76(z) == pytest.approx(expected, abs=1e-2)


@pytest.mark.parametrize(("z", "name"), DISPATCH)
def test_us76_temperature_calls_the_right_layer(z, name):
    """The result is the one of the layer containing Z."""
    assert env.temperature_us76(z) == getattr(env, name)(z)


@pytest.mark.parametrize("boundary", [91000.0, 110000.0, 120000.0])
def test_us76_temperature_is_continuous_above_86_km(boundary):
    """No jump between two layers of the kinetic temperature."""
    below = env.temperature_us76(boundary - 1e-6)
    above = env.temperature_us76(boundary + 1e-6)
    assert below == pytest.approx(above, abs=1e-3)


def test_us76_temperature_jump_below_86_km():
    """T_M becomes T at 86 km: the M / M0 correction gives a small jump.

    The correction between 80 and 86 km is neglected.
    """
    below = env.temperature_us76(np.nextafter(86000.0, 0.0))
    above = env.temperature_us76(86000.0)
    assert below - above == pytest.approx(0.0786, abs=1e-3)


def test_us76_temperature_at_86_km_is_the_kinetic_temperature():
    """At 86 km exactly, T7 is returned, as the kinetic layer starts there."""
    assert env.temperature_us76(86000.0) == pytest.approx(
        T_ISOTHERMAL, abs=1e-4)
    assert env.temperature_us76(86000.0) == env._isothermal_layer_temperature(
        86000.0)


def test_us76_temperature_is_constant_just_above_86_km():
    """T stays at T7 from 86 km on, with no jump."""
    assert env.temperature_us76(86000.001) == env.temperature_us76(86000.0)


@pytest.mark.parametrize("z", [0.0, 1000000.0])
def test_us76_temperature_limits_are_accepted(z):
    """The surface and the top of the model return a number."""
    assert np.isfinite(env.temperature_us76(z))


def test_us76_temperature_range_on_the_whole_model():
    """A value is returned everywhere, within the model range."""
    for z in np.linspace(0.0, 1000000.0, 5000):
        assert 186.8 < env.temperature_us76(z) <= 1000.0


@pytest.mark.parametrize("value", VALID_NUMBERS)
def test_us76_temperature_accepted_number_types(value):
    """int, float and numpy numbers give the same result."""
    assert env.temperature_us76(value) == pytest.approx(
        env.temperature_us76(100.0), rel=1e-6)


@pytest.mark.parametrize("bad", [*INVALID_TYPES, None, np.array([1.0])])
def test_us76_temperature_wrong_type_raises(bad):
    """Only a single real number is accepted."""
    with pytest.raises(TypeError):
        env.temperature_us76(bad)


@pytest.mark.parametrize(
    "outside", [-1000.0, -1.0, -1e-9, 1000000.1, 1e9, np.inf])
def test_us76_temperature_out_of_interval_raises(outside):
    """Below the sea level or above 1000 km."""
    with pytest.raises(ValueError, match="interval"):
        env.temperature_us76(outside)


@pytest.mark.parametrize("nan", NAN_VALUES)
def test_us76_temperature_nan_raises(nan):
    """A nan altitude is refused."""
    with pytest.raises(ValueError, match="nan"):
        env.temperature_us76(nan)

# =========================
#   PRESSURE (0 - 86km)
# =========================

@pytest.mark.parametrize(("h", "expected"), PRESSURE_BASES)
def test_pressure_at_layer_bases(h, expected):
    """P at the base of each layer."""
    assert env._pressure_86km(to_z(h)) == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize(("z", "expected"), TABLE_PRESSURES)
def test_pressure_against_us76_table(z, expected):
    """P matches Table I on the whole model."""
    assert env._pressure_86km(z) == pytest.approx(expected, rel=2e-4)


def test_pressure_at_sea_level_is_exact():
    """P0 = 101325 Pa."""
    assert env._pressure_86km(0.0) == 101325.0


@pytest.mark.parametrize("h", [base for base, _ in PRESSURE_BASES[1:]])
def test_pressure_is_continuous(h):
    """No jump when going from one layer to the next."""
    below = env._pressure_86km(to_z(h - 1e-6))
    above = env._pressure_86km(to_z(h + 1e-6))
    assert below == pytest.approx(above, rel=1e-8)


def test_pressure_is_decreasing():
    """P strictly decreases with the altitude and stays positive."""
    values = [env._pressure_86km(z) for z in np.linspace(0.0, 86000.0, 5000)]
    assert all(a > b for a, b in zip(values, values[1:], strict=False))
    assert values[-1] > 0


@pytest.mark.parametrize(("base", "top", "_gradient"), LAYER_GRADIENTS)
def test_pressure_hydrostatic_equilibrium(base, top, _gradient):
    """DP/dH = -rho * g0, with rho = P * M0 / (R* * T_M), in each layer."""
    h = (base + top) / 2
    step = 1.0
    z = to_z(h)
    slope = (env._pressure_86km(to_z(h + step))
             - env._pressure_86km(to_z(h - step))) / (2 * step)
    density = (env._pressure_86km(z) * 28.9644
               / (8314.32 * env._molecular_scale_temperature(z)))
    assert slope == pytest.approx(-density * 9.80665, rel=1e-6)


@pytest.mark.parametrize("value", VALID_NUMBERS)
def test_pressure_accepted_number_types(value):
    """int, float and numpy numbers give the same result."""
    assert env._pressure_86km(value) == pytest.approx(
        env._pressure_86km(100.0), rel=1e-6)


def test_pressure_constants_are_not_modified():
    """Calling the function does not alter the constant tables."""
    before = list(env.env_const.P_b)
    env._pressure_86km(40000.0)
    assert env.env_const.P_b == before


@pytest.mark.parametrize("bad", [*INVALID_TYPES, None, np.array([1.0])])
def test_pressure_wrong_type_raises(bad):
    """Only a single real number is accepted."""
    with pytest.raises(TypeError):
        env._pressure_86km(bad)


@pytest.mark.parametrize(
    "outside", [-1000.0, -1.0, -1e-9, 86000.1, 1e9, np.inf])
def test_pressure_out_of_interval_raises(outside):
    """Below the sea level or above 86 km."""
    with pytest.raises(ValueError, match="interval"):
        env._pressure_86km(outside)


@pytest.mark.parametrize("nan", NAN_VALUES)
def test_pressure_nan_raises(nan):
    """A nan altitude is refused."""
    with pytest.raises(ValueError, match="nan"):
        env._pressure_86km(nan)

# =========================
#   PRESSURE (86 - 1000km)
# =========================

# _gravitational_acceleration

@pytest.mark.parametrize(("z", "expected"), TABLE_GRAVITY)
def test_gravity_against_us76_table(z, expected):
    """G matches the US76 values."""
    assert env._gravitational_acceleration(z) == pytest.approx(
        expected, abs=1e-3)


def test_gravity_at_sea_level_is_g0():
    """G equals g0 at the surface."""
    assert env._gravitational_acceleration(0.0) == 9.80665


def test_gravity_is_decreasing_and_positive():
    """G strictly decreases with the altitude."""
    values = [env._gravitational_acceleration(z)
              for z in np.linspace(0.0, 1000000.0, 1000)]
    assert all(a > b for a, b in zip(values, values[1:], strict=False))
    assert values[-1] > 0


@pytest.mark.parametrize("z", [1000.0, 86000.0, 500000.0])
def test_gravity_is_consistent_with_geopotential_altitude(z):
    """DH/dZ = g(Z) / g0, the definition of the geopotential altitude."""
    step = 1.0
    slope = (env.altitude_conversion(Z=z + step, H=None)
             - env.altitude_conversion(Z=z - step, H=None)) / (2 * step)
    assert env._gravitational_acceleration(z) / 9.80665 == pytest.approx(
        slope, rel=1e-7)


@pytest.mark.parametrize("value", VALID_NUMBERS)
def test_gravity_accepted_number_types(value):
    """int, float and numpy numbers give the same result."""
    assert env._gravitational_acceleration(value) == pytest.approx(
        env._gravitational_acceleration(100.0), rel=1e-6)


@pytest.mark.parametrize("bad", [*INVALID_TYPES, None, np.array([1.0])])
def test_gravity_wrong_type_raises(bad):
    """Only a single real number is accepted."""
    with pytest.raises(TypeError):
        env._gravitational_acceleration(bad)


@pytest.mark.parametrize("negative", [-1.0, -1e-9, -1000.0, -R0])
def test_gravity_negative_altitude_raises(negative):
    """Below the sea level."""
    with pytest.raises(ValueError, match="interval"):
        env._gravitational_acceleration(negative)


@pytest.mark.parametrize("nan", NAN_VALUES)
def test_gravity_nan_raises(nan):
    """A nan altitude is refused."""
    with pytest.raises(ValueError, match="nan"):
        env._gravitational_acceleration(nan)

# _temperature_gradient and others

@pytest.mark.parametrize("z", [86000.0, 88000.0, 91000.0])
def test_isothermal_gradient_is_zero(z):
    """Equation 26: no gradient from 86 to 91 km."""
    assert env._isothermal_layer_temperature_gradient(z) == 0.0


@pytest.mark.parametrize(
    ("z", "expected", "tolerance"),
    [(91000.0, 0.0, 1e-12), (110000.0, 0.012, 1e-6)],
)
def test_ellipse_gradient_at_the_ends(z, expected, tolerance):
    """Equation 28: from 0 at 91 km to 12 K/km at 110 km."""
    assert env._ellipse_layer_temperature_gradient(z) == pytest.approx(
        expected, abs=tolerance)


def test_ellipse_gradient_is_increasing():
    """The slope of the elliptical profile increases with the altitude."""
    values = [env._ellipse_layer_temperature_gradient(z)
              for z in np.linspace(91000.0, 110000.0, 200)]
    assert all(a < b for a, b in zip(values, values[1:], strict=False))


@pytest.mark.parametrize("z", [110000.0, 115000.0, 120000.0])
def test_positive_gradient_is_constant(z):
    """Equation 30: 12 K/km from 110 to 120 km."""
    assert env._positive_gradient_temperature_gradient(z) == 0.012


def test_exponential_gradient_starts_at_12_k_per_km():
    """Equation 32: continuous with the layer below at 120 km."""
    assert env._exponential_temperature_gradient(120000.0) == pytest.approx(
        0.012, abs=1e-12)


def test_exponential_gradient_is_decreasing_and_positive():
    """T tends to the exospheric temperature."""
    values = [env._exponential_temperature_gradient(z)
              for z in np.linspace(120000.0, 1000000.0, 500)]
    assert all(a > b for a, b in zip(values, values[1:], strict=False))
    assert values[-1] > 0


@pytest.mark.parametrize("z", GRADIENT_CHECK_POINTS)
def test_gradient_matches_the_temperature_profile(z):
    """The gradient is the numerical derivative of the temperature."""
    step = 1.0
    slope = (env.temperature_us76(z + step)
             - env.temperature_us76(z - step)) / (2 * step)
    assert env._temperature_gradient(z) == pytest.approx(slope, abs=1e-9)


def test_gradient_integrates_to_the_temperature():
    """The integral of dT/dZ gives back T(1000 km) - T(86 km)."""
    z = np.linspace(86000.0, 1000000.0, 100000)
    values = np.array([env._temperature_gradient(value) for value in z])
    integral = np.sum((values[1:] + values[:-1]) / 2 * np.diff(z))
    expected = env.temperature_us76(1000000.0) - T_ISOTHERMAL
    assert integral == pytest.approx(expected, abs=1e-2)


@pytest.mark.parametrize("boundary", [91000.0, 110000.0, 120000.0])
def test_gradient_is_continuous(boundary):
    """The US76 temperature has a continuous first derivative."""
    below = env._temperature_gradient(boundary - 1e-6)
    above = env._temperature_gradient(boundary + 1e-6)
    assert below == pytest.approx(above, abs=1e-6)


@pytest.mark.parametrize(("z", "name"), GRADIENT_DISPATCH)
def test_gradient_calls_the_right_layer(z, name):
    """The result is the one of the layer containing Z."""
    assert env._temperature_gradient(z) == getattr(env, name)(z)


@pytest.mark.parametrize("z", [86000.0, 1000000.0])
def test_gradient_limits_are_accepted(z):
    """The bottom and the top of the upper model return a number."""
    assert np.isfinite(env._temperature_gradient(z))


@pytest.mark.parametrize(("name", "low", "high"), GRADIENT_FUNCTIONS)
def test_gradient_accepted_number_types(name, low, high):
    """int, float and numpy numbers give the same result."""
    function = getattr(env, name)
    middle = (low + high) / 2
    expected = function(middle)
    for value in (int(middle), np.float64(middle), np.float32(middle),
                  np.int64(middle)):
        assert function(value) == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize(("name", "low", "high"), GRADIENT_FUNCTIONS)
def test_gradient_out_of_interval_raises(name, low, high):
    """An altitude outside of the function range is refused."""
    function = getattr(env, name)
    for outside in (-1.0, 0.0, low - 0.1, high + 0.1, np.inf):
        with pytest.raises(ValueError, match="interval"):
            function(outside)


@pytest.mark.parametrize(("name", "low", "high"), GRADIENT_FUNCTIONS)
@pytest.mark.parametrize("nan", NAN_VALUES)
def test_gradient_nan_raises(name, low, high, nan):
    """A nan altitude is refused."""
    with pytest.raises(ValueError, match="nan"):
        getattr(env, name)(nan)


@pytest.mark.parametrize(("name", "low", "high"), GRADIENT_FUNCTIONS)
@pytest.mark.parametrize("bad", [*INVALID_TYPES, None, np.array([1.0])])
def test_gradient_wrong_type_raises(name, low, high, bad):
    """Only a single real number is accepted."""
    with pytest.raises(TypeError):
        getattr(env, name)(bad)

# _eddy_coeff_diff and others

@pytest.mark.parametrize(("z", "expected"), EDDY_VALUES)
def test_eddy_coefficient_values(z, expected):
    """K matches equations 7a, 7b and 7c on the whole model."""
    assert env._eddy_coeff_diff(z) == pytest.approx(expected, abs=1e-3)


@pytest.mark.parametrize("z", [86000.0, 90000.0, 94999.0])
def test_eddy_region_a_is_constant(z):
    """Equation 7a: K = 1.2e2 m²/s for 86 <= Z < 95 km."""
    assert env._eddy_coeff_region_a(z) == 120


@pytest.mark.parametrize(("z", "expected"), EDDY_VALUES[2:9])
def test_eddy_region_b_values(z, expected):
    """Equation 7b: the altitude is expressed in km in the formula."""
    assert env._eddy_coeff_region_b(z) == pytest.approx(expected, abs=1e-3)


def test_eddy_region_b_formula():
    """K = K7 * exp(1 - 400 / (400 - (Z - 95)^2)), Z in km."""
    z = 103000.0
    km = z / 1000
    expected = 120 * np.exp(1 - 400 / (400 - (km - 95) ** 2))
    assert env._eddy_coeff_region_b(z) == pytest.approx(expected, rel=1e-12)


def test_eddy_coefficient_reaches_zero_at_115_km_without_warning():
    """K is zero at 115 km, where the formula of the region B diverges."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert env._eddy_coeff_diff(115000.0) == 0.0


def test_eddy_region_b_just_below_115_km_is_tiny():
    """K tends to zero, with no warning, right before 115 km."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        value = env._eddy_coeff_region_b(np.nextafter(115000.0, 0.0))
    assert 0.0 <= value < 1e-3


@pytest.mark.parametrize("z", [115000.0, 300000.0, 999999.0, 1000000.0])
def test_eddy_region_c_is_zero(z):
    """Equation 7c: no eddy diffusion for 115 <= Z <= 1000 km."""
    assert env._eddy_coeff_region_c(z) == 0


def test_eddy_coefficient_at_the_region_boundaries_is_continuous():
    """K is continuous at 95 and at 115 km."""
    for boundary in (95000.0, 115000.0):
        below = env._eddy_coeff_diff(boundary - 1e-6)
        above = env._eddy_coeff_diff(boundary + 1e-6)
        assert below == pytest.approx(above, abs=1e-3)


def test_eddy_coefficient_is_decreasing_and_never_negative():
    """K never increases with the altitude, and is never negative."""
    values = [env._eddy_coeff_diff(z)
              for z in np.linspace(86000.0, 1000000.0, 3000,
                                   endpoint=False)]
    assert all(a >= b for a, b in zip(values, values[1:], strict=False))
    assert min(values) >= 0.0


@pytest.mark.parametrize(("name", "low", "high"), EDDY_FUNCTIONS[:2])
def test_eddy_upper_bound_is_excluded(name, low, high):
    """Regions A and B are half-open: Z is below the upper bound."""
    with pytest.raises(ValueError, match="interval"):
        getattr(env, name)(high)


def test_eddy_region_c_includes_1000_km():
    """The top of the model, 1000 km, belongs to the region C: K = 0."""
    assert env._eddy_coeff_region_c(1000000.0) == 0
    assert env._eddy_coeff_region_c(1000000) == 0


@pytest.mark.parametrize("z", [1000000.5, 1000001.0, 2.0e6])
def test_eddy_region_c_above_1000_km_raises(z):
    """Above the model, the region C refuses the height."""
    with pytest.raises(ValueError, match="interval"):
        env._eddy_coeff_region_c(z)


@pytest.mark.parametrize("z", [1000000, 1000000.0, np.float64(1000000)])
def test_eddy_coefficient_is_available_at_1000_km(z):
    """The model goes up to 1000 km: K is 0 there, as in the region C."""
    assert env._eddy_coeff_diff(z) == 0


@pytest.mark.parametrize("z", [1000000.5, 1000001.0, 2.0e6])
def test_eddy_coefficient_above_1000_km_raises(z):
    """Above the model, K is refused."""
    with pytest.raises(ValueError, match="interval"):
        env._eddy_coeff_diff(z)


@pytest.mark.parametrize(("name", "low", "high"), EDDY_FUNCTIONS)
def test_eddy_lower_bound_is_included(name, low, high):
    """The lower bound of each region is accepted."""
    assert np.isfinite(getattr(env, name)(low))


def test_eddy_coefficient_is_smooth_at_95_km():
    """The slope of K is zero at 95 km, where the formula is at a maximum."""
    step = 1.0
    slope = (env._eddy_coeff_diff(95000.0 + step)
             - env._eddy_coeff_diff(95000.0)) / step
    assert slope == pytest.approx(0.0, abs=1e-3)


@pytest.mark.parametrize(("z", "name"), [
    (90000.0, "_eddy_coeff_region_a"),
    (105000.0, "_eddy_coeff_region_b"),
    (500000.0, "_eddy_coeff_region_c"),
])
def test_eddy_coefficient_calls_the_right_region(z, name):
    """The result is the one of the region containing Z."""
    assert env._eddy_coeff_diff(z) == getattr(env, name)(z)


@pytest.mark.parametrize(("name", "low", "high"), EDDY_FUNCTIONS)
def test_eddy_accepted_number_types(name, low, high):
    """int, float and numpy numbers give the same result."""
    function = getattr(env, name)
    middle = (low + high) / 2
    expected = function(middle)
    for value in (int(middle), np.float64(middle), np.float32(middle),
                  np.int64(middle)):
        assert function(value) == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize(("name", "low", "high"), EDDY_FUNCTIONS)
def test_eddy_out_of_interval_raises(name, low, high):
    """An altitude outside of the function range is refused."""
    function = getattr(env, name)
    for outside in (-1.0, 0.0, low - 0.1, high + 0.1, np.inf):
        with pytest.raises(ValueError, match="interval"):
            function(outside)


@pytest.mark.parametrize(("name", "low", "high"), EDDY_FUNCTIONS)
@pytest.mark.parametrize("nan", NAN_VALUES)
def test_eddy_nan_raises(name, low, high, nan):
    """A nan altitude is refused."""
    with pytest.raises(ValueError, match="nan"):
        getattr(env, name)(nan)


@pytest.mark.parametrize(("name", "low", "high"), EDDY_FUNCTIONS)
@pytest.mark.parametrize("bad", [*INVALID_TYPES, None, np.array([1.0])])
def test_eddy_wrong_type_raises(name, low, high, bad):
    """Only a single real number is accepted."""
    with pytest.raises(TypeError):
        getattr(env, name)(bad)

# number_density_N2

@pytest.mark.parametrize(("z", "expected"), TABLE_N2)
def test_n2_against_us76_table(z, expected):
    """N2 matches the Table VIII, rounded to four significant digits."""
    assert env.number_density_N2(z) == pytest.approx(expected, rel=1e-3)


def test_n2_at_86_km_is_the_boundary_value():
    """The integral is zero at 86 km: n is the value of the Table 9."""
    assert env.number_density_N2(86000.0) == pytest.approx(
        N2_AT_86_KM, rel=1e-12)


def test_n2_just_above_86_km_is_continuous():
    """No jump of n at the bottom of the model."""
    assert env.number_density_N2(86000.001) == pytest.approx(
        N2_AT_86_KM, rel=1e-5)


def test_n2_is_decreasing_and_positive():
    """N2 strictly decreases from 86 to 1000 km."""
    values = [env.number_density_N2(z)
              for z in np.linspace(86000.0, 1000000.0, 60)]
    assert all(a > b for a, b in zip(values, values[1:], strict=False))
    assert min(values) > 0


@pytest.mark.parametrize("z", [90000.0, 95000.0, 105000.0, 120000.0,
                               300000.0, 700000.0])
def test_n2_satisfies_the_differential_equation(z):
    """Equation 38: d ln(n * T) / dZ = -M * g / (R* * T).

    M is the sea-level molecular weight up to 100 km, and the molecular
    weight of N2 above.
    """
    step = 100.0
    low, high = z - step, z + step
    slope = (np.log(env.number_density_N2(high) * env.temperature_us76(high))
             - np.log(env.number_density_N2(low)
                      * env.temperature_us76(low))) / (2 * step)
    mass = 28.9644 if z <= 100000.0 else 28.0134
    expected = -(mass * env._gravitational_acceleration(z)
                 / (8314.32 * env.temperature_us76(z)))
    assert slope == pytest.approx(expected, rel=1e-3)


def test_n2_is_continuous_at_100_km():
    """M changes at 100 km, but the integral stays continuous."""
    below = env.number_density_N2(100000.0 - 1e-3)
    above = env.number_density_N2(100000.0 + 1e-3)
    assert below == pytest.approx(above, rel=1e-6)


def test_n2_slope_changes_with_the_molecular_weight_at_100_km():
    """The slope of ln(n * T) changes by M0 / M(N2) across 100 km."""
    step = 500.0

    def slope(z):
        return (np.log(env.number_density_N2(z + step)
                       * env.temperature_us76(z + step))
                - np.log(env.number_density_N2(z - step)
                         * env.temperature_us76(z - step))) / (2 * step)

    def g_over_rt(z):
        return (env._gravitational_acceleration(z)
                / (8314.32 * env.temperature_us76(z)))

    assert -slope(98000.0) / g_over_rt(98000.0) == pytest.approx(
        28.9644, rel=2e-3)
    assert -slope(102000.0) / g_over_rt(102000.0) == pytest.approx(
        28.0134, rel=2e-3)


@pytest.mark.parametrize("value", [90000, np.float64(90000.0),
                                   np.float32(90000.0), np.int64(90000)])
def test_n2_accepted_number_types(value):
    """int, float and numpy numbers give the same result."""
    assert env.number_density_N2(value) == pytest.approx(
        env.number_density_N2(90000.0), rel=1e-9)


@pytest.mark.parametrize("specie", list(TABLE_9_AT_86_KM))
def test_table_9_densities_at_86_km(specie):
    """The project's table_9 is the table 9 of the standard."""
    assert env.env_const.table_9[specie] == TABLE_9_AT_86_KM[specie]


def test_table_9_has_no_other_species():
    """Nothing is missing, nothing is added (H starts at 150 km)."""
    assert set(env.env_const.table_9) == set(TABLE_9_AT_86_KM)


def test_n2_constants_are_not_modified():
    """Calling the function does not alter the constant tables."""
    table_9 = dict(env.env_const.table_9)
    table_5 = [list(row) for row in env.env_const.table_5]
    env.number_density_N2(150000.0)
    assert env.env_const.table_9 == table_9
    assert [list(row) for row in env.env_const.table_5] == table_5


@pytest.mark.parametrize("bad", [*INVALID_TYPES, None, np.array([1.0])])
def test_n2_wrong_type_raises(bad):
    """Only a single real number is accepted."""
    with pytest.raises(TypeError):
        env.number_density_N2(bad)


@pytest.mark.parametrize("outside", [-1.0, 0.0, 85999.9, 1000000.1, 1e9,
                                     np.inf])
def test_n2_out_of_interval_raises(outside):
    """Below 86 km or above 1000 km."""
    with pytest.raises(ValueError, match="interval"):
        env.number_density_N2(outside)


@pytest.mark.parametrize("nan", NAN_VALUES)
def test_n2_nan_raises(nan):
    """A nan altitude is refused."""
    with pytest.raises(ValueError, match="nan"):
        env.number_density_N2(nan)

# grid_number_density
# The function receives the heights of the grid in an array, which can
# have steps of different lengths.


N2_GRIDS = {}


def n2_grid_from(heights):
    """Grid computed once per array of heights, as it is slow."""
    key = tuple(heights)
    if key not in N2_GRIDS:
        N2_GRIDS[key] = env.grid_number_density(np.array(heights), "N2")
    return N2_GRIDS[key]


def n2_heights(lower, upper, step):
    """Regular heights from lower to upper (the last step can be shorter)."""
    return np.append(np.arange(lower, upper, step), upper)


def n2_grid(lower, upper, step):
    """Grid of regular steps."""
    return n2_grid_from(n2_heights(lower, upper, step))


@pytest.mark.parametrize(("lower", "upper", "step"), GRID_CASES)
def test_n2_grid_is_an_array_of_two_columns(lower, upper, step):
    """The grid is a numpy array of (height, number density) rows."""
    grid = n2_grid(lower, upper, step)
    assert isinstance(grid, np.ndarray)
    assert grid.ndim == 2
    assert grid.shape[1] == 2
    assert np.issubdtype(grid.dtype, np.floating)


@pytest.mark.parametrize(("lower", "upper", "step"), GRID_CASES)
def test_n2_grid_has_one_row_per_given_height(lower, upper, step):
    """The first column is exactly the given heights."""
    heights = n2_heights(lower, upper, step)
    grid = n2_grid(lower, upper, step)
    assert grid.shape[0] == len(heights)
    assert grid[:, 0] == pytest.approx(heights)


@pytest.mark.parametrize("heights", IRREGULAR_GRIDS)
def test_n2_grid_irregular_steps_are_kept(heights):
    """Steps of different lengths give rows at exactly those heights."""
    grid = n2_grid_from(heights)
    assert grid[:, 0] == pytest.approx(heights)
    assert not np.allclose(np.diff(grid[:, 0]), np.diff(grid[:, 0])[0])


@pytest.mark.parametrize(("lower", "upper", "step"), GRID_CASES)
def test_n2_grid_heights_are_strictly_increasing(lower, upper, step):
    """The heights are sorted, which np.interp needs."""
    heights = n2_grid(lower, upper, step)[:, 0]
    assert np.all(np.diff(heights) > 0)


def test_n2_grid_last_step_is_shorter_when_the_step_does_not_divide():
    """86000 to 88000 with 700 m: 700, 700, then 600."""
    steps = np.diff(n2_grid(86000, 88000, 700)[:, 0])
    assert steps == pytest.approx([700.0, 700.0, 600.0])


@pytest.mark.parametrize(("lower", "upper", "step"), GRID_CASES)
def test_n2_grid_densities_are_the_ones_of_the_reference_function(
        lower, upper, step):
    """Each row is the number density of N2 at its height."""
    for height, density in n2_grid(lower, upper, step):
        assert density == pytest.approx(
            env.number_density_N2(height), rel=1e-12)


@pytest.mark.parametrize("heights", IRREGULAR_GRIDS)
def test_n2_grid_irregular_densities_are_the_reference_ones(heights):
    """Irregular grids also hold the reference densities."""
    for height, density in n2_grid_from(heights):
        assert density == pytest.approx(
            env.number_density_N2(height), rel=1e-12)


def test_n2_grid_starts_at_the_boundary_value_of_the_us76():
    """At 86 km, n(N2) is the value of the Table 9."""
    assert n2_grid(86000, 88000, 500)[0, 1] == pytest.approx(
        N2_AT_86_KM, rel=1e-12)


@pytest.mark.parametrize(("lower", "upper", "step"), GRID_CASES)
def test_n2_grid_densities_are_decreasing_and_positive(lower, upper, step):
    """N2 decreases with the altitude."""
    densities = n2_grid(lower, upper, step)[:, 1]
    assert np.all(densities > 0)
    assert np.all(np.diff(densities) < 0)


def test_n2_grid_matches_the_us76_table_at_tabulated_heights():
    """The Table VIII heights are on the grid and match its values."""
    grid = n2_grid(86000, 88000, 500)
    expected = {86000.0: 1.130e20, 87000.0: 9.456e19, 88000.0: 7.915e19}
    found = 0
    for height, density in grid:
        if height in expected:
            found += 1
            assert density == pytest.approx(expected[height], rel=1e-3)
    assert found == len(expected)


def test_n2_grid_interpolation_matches_the_reference_function():
    """Linear interpolation of ln(n) between two points is accurate.

    This is how the grid will be used: the error of the interpolation must
    be negligible compared with the rounding of the US76 tables.
    """
    grid = n2_grid(86000, 88000, 500)
    heights = np.array([86250.0, 86750.0, 87250.0, 87750.0])
    interpolated = np.exp(np.interp(heights, grid[:, 0], np.log(grid[:, 1])))
    for height, value in zip(heights, interpolated, strict=True):
        assert value == pytest.approx(
            env.number_density_N2(height), rel=1e-4)


def test_n2_grid_across_100_km_has_the_two_molecular_weights():
    """The slope of ln(n) changes with M at 100 km, so the grid does too."""
    grid = n2_grid(99000.0, 101000.0, 500.0)
    slopes = np.diff(np.log(grid[:, 1])) / np.diff(grid[:, 0])
    assert np.all(slopes < 0)
    assert abs(slopes[0]) > abs(slopes[-1]) * 0.9


@pytest.mark.parametrize("dtype", [int, float, np.float32, np.int32,
                                   np.int64, np.float64])
def test_n2_grid_accepted_array_dtypes(dtype):
    """The heights can be stored in any numeric array."""
    heights = np.array([86000, 86500], dtype=dtype)
    grid = env.grid_number_density(heights, "N2")
    assert grid == pytest.approx(n2_grid_from([86000.0, 86500.0]))


def test_n2_grid_does_not_modify_the_given_heights():
    """The array given by the user is left untouched."""
    heights = np.array([86000.0, 86500.0, 87000.0])
    copy = heights.copy()
    env.grid_number_density(heights, "N2")
    assert np.array_equal(heights, copy)


def test_n2_grid_single_height_is_accepted():
    """One height gives a grid of one row."""
    grid = env.grid_number_density(np.array([86000.0]), "N2")
    assert grid.shape == (1, 2)


def test_n2_grid_the_whole_model_range_is_accepted():
    """The first and last heights of the model are valid."""
    grid = env.grid_number_density(np.array([86000.0, 1000000.0]), "N2")
    assert grid[:, 0] == pytest.approx([86000.0, 1000000.0])
    assert grid[0, 1] == pytest.approx(N2_AT_86_KM, rel=1e-12)
    assert grid[1, 1] == pytest.approx(4.626e5, rel=1e-3)


@pytest.mark.parametrize("bad", [[86000.0, 86500.0], (86000.0, 86500.0),
                                 86000.0, 86000, None, "86000", {1: 2}])
def test_n2_grid_heights_must_be_a_numpy_array(bad):
    """A list, a tuple or a single number is not accepted as the heights."""
    with pytest.raises(TypeError):
        env.grid_number_density(bad, "N2")


@pytest.mark.parametrize("bad", [np.array(["a", "b"]),
                                 np.array([True, False]),
                                 np.array([86000.0, None], dtype=object),
                                 np.array([[86000.0, 87000.0]])])
def test_n2_grid_heights_must_be_numbers_in_a_one_dimensional_array(bad):
    """Strings, booleans, objects and 2D arrays are refused."""
    with pytest.raises(TypeError):
        env.grid_number_density(bad, "N2")


@pytest.mark.parametrize("height", [85999.0, 0.0, -1.0, 1000000.1, 1e9,
                                    np.inf, -np.inf])
def test_n2_grid_height_out_of_the_model_raises(height):
    """Each height must lie between 86 and 1000 km."""
    with pytest.raises(ValueError, match="out of bound"):
        env.grid_number_density(np.array([height]), "N2")
    if height > 86500.0:
        with pytest.raises(ValueError, match="out of bound"):
            env.grid_number_density(np.array([86500.0, height]), "N2")


def test_n2_grid_height_out_of_the_model_is_found_at_any_position():
    """The first, a middle and the last height are all checked."""
    for heights in ([85000.0, 86500.0, 87000.0],
                    [86000.0, 1000001.0, 1000002.0],
                    [86000.0, 86500.0, 1000001.0]):
        with pytest.raises(ValueError, match="out of bound"):
            env.grid_number_density(np.array(heights), "N2")


@pytest.mark.parametrize("heights", [[87000.0, 86500.0],
                                     [86000.0, 87000.0, 86500.0],
                                     [86000.0, 87500.0, 87000.0, 87700.0],
                                     [86000.0, 87000.0, 87000.0],
                                     [87000.0, 87000.0]])
def test_n2_grid_decreasing_or_repeated_heights_raise(heights):
    """The heights must strictly increase."""
    with pytest.raises(ValueError, match="previous"):
        env.grid_number_density(np.array(heights), "N2")


def test_n2_grid_empty_heights_raise():
    """A grid without any height is refused."""
    with pytest.raises(ValueError, match="empty"):
        env.grid_number_density(np.array([]), "N2")


@pytest.mark.parametrize("nan", NAN_VALUES)
def test_n2_grid_nan_raises(nan):
    """A nan in the heights is refused, at any position."""
    for heights in ([nan, 87000.0], [86000.0, nan, 87000.0],
                    [86000.0, nan]):
        with pytest.raises(ValueError, match="nan"):
            env.grid_number_density(np.array(heights), "N2")

# _operations_on_zone
# It returns (phi, heights) on a fine mesh of one zone, where phi is the
# cumulative integral of sqrt(|L''|) and L = ln(n(N2)).

# (lower bound, upper bound, mesh points, molar mass, specie) of the two
# zones of N2.
ZONE_BELOW = (86000, 100000, 20001, M_SEA_LEVEL, "N2")
ZONE_ABOVE = (100000, 1000000, 20001, TABLE_3_AIR["N2"][0], "N2")

ZONES = {}


def zone(args):
    """Zone computed once, as it loops over thousands of heights."""
    if args not in ZONES:
        ZONES[args] = env._operations_on_zone(*args)
    return ZONES[args]


@pytest.mark.parametrize("args", [ZONE_BELOW, ZONE_ABOVE])
def test_zone_returns_two_arrays_of_the_mesh_size(args):
    """Phi and heights have one value per point of the mesh."""
    phi, heights = zone(args)
    assert isinstance(phi, np.ndarray)
    assert isinstance(heights, np.ndarray)
    assert phi.shape == heights.shape == (args[2],)


@pytest.mark.parametrize("args", [ZONE_BELOW, ZONE_ABOVE])
def test_zone_mesh_includes_both_bounds(args):
    """The mesh is regular and includes the bounds (100 km in both)."""
    heights = zone(args)[1]
    assert heights[0] == args[0]
    assert heights[-1] == args[1]
    assert np.diff(heights) == pytest.approx(
        (args[1] - args[0]) / (args[2] - 1), rel=1e-6)


@pytest.mark.parametrize("args", [ZONE_BELOW, ZONE_ABOVE])
def test_zone_phi_starts_at_zero_and_strictly_increases(args):
    """Phi must be invertible."""
    phi = zone(args)[0]
    assert phi[0] == 0
    assert np.all(np.diff(phi) > 0)
    assert np.all(np.isfinite(phi))


@pytest.mark.parametrize(("args", "z", "rel"), [
    (ZONE_BELOW, 90000.0, 5e-2),
    (ZONE_ABOVE, 120500.0, 5e-3),
    (ZONE_ABOVE, 200000.0, 2e-2),
])
def test_zone_phi_slope_is_the_curvature_of_the_us76_density(args, z, rel):
    """Check dphi/dZ = sqrt(|L''|), L'' taken from number_density_N2.

    The reference does not use the function under test: it is a second
    difference of ln(n) computed with the equation 38 of the US76.
    """
    phi, heights = zone(args)
    index = int(np.argmin(np.abs(heights - z)))
    center = heights[index]
    slope = ((phi[index + 1] - phi[index - 1])
             / (heights[index + 1] - heights[index - 1]))
    d = 50.0
    ln_n = [np.log(env.number_density_N2(center + k * d))
            for k in (-1, 0, 1)]
    second = (ln_n[0] - 2 * ln_n[1] + ln_n[2]) / d**2
    assert slope == pytest.approx(np.sqrt(abs(second)), rel=rel)


def test_zone_integrals():
    """Orders of magnitude of the integral of sqrt(|L''|) in each zone."""
    assert zone(ZONE_BELOW)[0][-1] == pytest.approx(0.2016, rel=1e-2)
    assert zone(ZONE_ABOVE)[0][-1] == pytest.approx(6.41, rel=1e-2)


def test_zone_integral_does_not_depend_on_the_mesh():
    """With enough points, the integral has converged."""
    fine = zone((86000, 100000, 40001, 28.9644, "N2"))[0][-1]
    assert zone(ZONE_BELOW)[0][-1] == pytest.approx(fine, rel=1e-3)


def test_zone_accepts_a_coarser_mesh():
    """The zone function itself has no minimum of 5000 points."""
    assert zone((86000, 100000, 307, 28.9644, "N2"))[0].shape == (307,)


@pytest.mark.parametrize("mesh_points", [1, 0, -20001])
def test_zone_mesh_without_two_points_raises(mesh_points):
    """A derivative needs at least two points."""
    with pytest.raises((ValueError, IndexError), match=r".+"):
        env._operations_on_zone(86000, 100000, mesh_points, 28.9644, "N2")


@pytest.mark.parametrize("args", [
    (86000.0, 100000, 20001, 28.9644, "N2"),
    (86000, "100000", 20001, 28.9644, "N2"),
    (86000, 100000, 20001.0, 28.9644, "N2"),
    (86000, 100000, None, 28.9644, "N2"),
    (86000, 100000, 20001, 28, "N2"),
    (86000, 100000, 20001, None, "N2"),
    (True, 100000, 20001, 28.9644, "N2"),
])
def test_zone_wrong_type_raises(args):
    """Bounds and mesh points are int, the molar mass is a float."""
    with pytest.raises(TypeError):
        env._operations_on_zone(*args)


@pytest.mark.parametrize(("lower", "upper"), [(80000, 100000),
                                              (100000, 1000001)])
def test_zone_out_of_the_model_raises(lower, upper):
    """The zone must stay inside the model."""
    with pytest.raises(ValueError, match="interval"):
        env._operations_on_zone(lower, upper, 20001, 28.9644, "N2")


def test_zone_swapped_bounds_raise():
    """The lower bound must be lower than the upper one."""
    with pytest.raises(ValueError, match="greater"):
        env._operations_on_zone(100000, 86000, 20001, 28.9644, "N2")


def test_zone_equal_bounds_raise():
    """A zone of zero length has no mesh."""
    with pytest.raises(ValueError, match=r".+"):
        env._operations_on_zone(90000, 90000, 20001, 28.9644, "N2")


# optimal_heights_number_density

# Mesh used for the tests (the value documented as optimal).
PRECISION = 20001
# Integral of sqrt(|L''|) over the whole model, for the theoretical error
# E = integral^2 / (8 * (N - 1)^2).
SQRT_CURVATURE_INTEGRAL = 6.607

OPTIMAL_GRIDS = {}


def optimal_heights(nb_points, precision=PRECISION):
    """Optimal heights computed once per set of arguments."""
    key = (nb_points, precision)
    if key not in OPTIMAL_GRIDS:
        OPTIMAL_GRIDS[key] = env.optimal_heights_number_density(*key, "N2")
    return OPTIMAL_GRIDS[key]


def midpoint_errors(heights):
    """Relative error of the interpolation at the middle of each interval."""
    grid = env.grid_number_density(heights, "N2")
    middles = 0.5 * (heights[:-1] + heights[1:])
    return np.array([
        abs(env.interpolate_number_density(z, grid)
            / env.number_density_N2(z) - 1)
        for z in middles])


ERRORS = {}


def errors_of(name, heights):
    """Errors computed once per grid, as they are slow."""
    if name not in ERRORS:
        ERRORS[name] = midpoint_errors(heights)
    return ERRORS[name]


@pytest.mark.parametrize("nb_points", [100, 300, 914])
def test_optimal_heights_size_bounds_and_order(nb_points):
    """N strictly increasing heights from 86 to 1000 km."""
    heights = optimal_heights(nb_points)
    assert isinstance(heights, np.ndarray)
    assert heights.shape == (nb_points,)
    assert heights[0] == 86000
    assert heights[-1] == 1000000
    assert np.all(np.diff(heights) > 0)


@pytest.mark.parametrize("nb_points", [100, 300, 914])
def test_optimal_heights_have_a_node_at_100_km(nb_points):
    """The slope of ln(n) jumps at 100 km: a node is needed there."""
    assert np.count_nonzero(optimal_heights(nb_points) == 100000) == 1


def test_optimal_heights_share_of_the_points_between_the_zones():
    """Intervals are proportional to the integral of each zone."""
    heights = optimal_heights(914)
    below = np.count_nonzero(heights < 100000)
    assert below == pytest.approx(913 * 0.2016 / SQRT_CURVATURE_INTEGRAL,
                                  abs=1)


def test_optimal_heights_converge_with_the_mesh():
    """A finer mesh does not move the nodes much."""
    assert optimal_heights(300) == pytest.approx(
        optimal_heights(300, 40001), abs=100.0)


def test_optimal_heights_are_deterministic():
    """Two calls give the same heights."""
    assert np.array_equal(
        env.optimal_heights_number_density(300, PRECISION, "N2"),
        optimal_heights(300))


def test_optimal_heights_error_reaches_the_theoretical_minimum():
    """The error is the same in every interval, and equal to E."""
    nb_points = 300
    errors = errors_of("optimal", optimal_heights(nb_points))
    theory = SQRT_CURVATURE_INTEGRAL**2 / (8 * (nb_points - 1)**2)
    assert errors.mean() == pytest.approx(theory, rel=0.1)
    assert errors.max() < 1.6 * theory


@pytest.mark.parametrize(("name", "heights"), [
    ("even", np.linspace(86000, 1000000, 300)),
    ("geomspace", np.geomspace(86000, 1000000, 300)),
])
def test_optimal_heights_are_better_than_simple_grids(name, heights):
    """The maximum error is much lower than with simple spacings."""
    optimal = errors_of("optimal", optimal_heights(300))
    assert 5 * optimal.max() < errors_of(name, heights).max()


@pytest.mark.parametrize("nb_points", [99, 17, 10, 3, 2, 1, 0, -300])
def test_optimal_heights_too_few_points_raise(nb_points):
    """At least 100 points: below about 18, 100 km would be lost."""
    with pytest.raises(ValueError, match="greater"):
        env.optimal_heights_number_density(nb_points, PRECISION, "N2")


def test_optimal_heights_minimum_values_are_accepted():
    """100 points and a mesh of 5000 points are the lowest values."""
    heights = env.optimal_heights_number_density(100, 5000, "N2")
    assert heights.shape == (100,)
    assert 100000 in heights


@pytest.mark.parametrize("precision", [4999, 50, 1, 0, -20001])
def test_optimal_heights_coarse_mesh_raises(precision):
    """A mesh that is too coarse is refused."""
    with pytest.raises(ValueError, match=r".+"):
        env.optimal_heights_number_density(300, precision, "N2")


@pytest.mark.parametrize(("nb_points", "precision"), [
    (300.5, PRECISION), ("300", PRECISION), (None, PRECISION),
    (300, 20001.0), (300, None),
])
def test_optimal_heights_wrong_type_raises(nb_points, precision):
    """Both arguments must be integers."""
    with pytest.raises(TypeError):
        env.optimal_heights_number_density(nb_points, precision, "N2")


# optimal_grid_N2 (stored in constants.py)

def test_stored_optimal_grid_is_up_to_date():
    """The .npy file must match what the functions compute today.

    If this fails, the table 5 or the grid functions changed: regenerate
    dof_3/data/optimal_grid_N2_901_20001.npy.
    """
    heights = env.optimal_heights_number_density(901, 20001, "N2")
    expected = env.grid_number_density(heights, "N2")
    stored = env_const.optimal_grid_N2
    assert stored.shape == expected.shape
    assert stored[:, 0] == pytest.approx(expected[:, 0], rel=1e-12)
    assert stored[:, 1] == pytest.approx(expected[:, 1], rel=1e-12)


def test_stored_optimal_grid_is_a_usable_read_only_constant():
    """Properties that the interpolation relies on, and no accidental edit."""
    stored = env_const.optimal_grid_N2
    assert stored.shape == (901, 2)
    assert not stored.flags.writeable
    assert np.all(np.isfinite(stored))
    assert np.all(stored[:, 1] > 0)
    assert np.all(np.diff(stored[:, 0]) > 0)
    assert stored[0, 0] == 86000
    assert stored[-1, 0] == 1000000
    assert 100000 in stored[:, 0]


# interpolate_number_density

INTERP_CACHE = {}


def interp_grid():
    """Build once a reference grid of 400 geometric heights."""
    if "grid" not in INTERP_CACHE:
        INTERP_CACHE["grid"] = env.grid_number_density(
            np.geomspace(86000, 1000000, 400), "N2")
    return INTERP_CACHE["grid"]


# A small hand-made grid: the expected values are easy to compute.
SMALL_GRID = np.array([[86000.0, 1.0e20], [90000.0, 1.0e18],
                       [100000.0, 1.0e16]])


@pytest.mark.parametrize("index", [0, 1, 57, 200, 398, 399])
def test_interpolate_is_exact_at_the_nodes(index):
    """At a node, the value of the grid is returned."""
    height, density = interp_grid()[index]
    assert env.interpolate_number_density(
        height, interp_grid()) == pytest.approx(density, rel=1e-12)


@pytest.mark.parametrize(("height", "expected"), [
    (88000.0, 1.0e19),                  # middle: geometric mean
    (87000.0, 10**19.5),                # a quarter
    (95000.0, 1.0e17),
])
def test_interpolate_is_linear_in_ln_n(height, expected):
    """Between two nodes, ln(n) is linear."""
    assert env.interpolate_number_density(
        height, SMALL_GRID) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("z", [86123.0, 90500.0, 99999.0, 100001.0,
                               120500.0, 200123.0, 546253.15, 999999.0])
def test_interpolate_against_the_reference_function(z):
    """Close to number_density_N2 away from the nodes."""
    assert env.interpolate_number_density(
        z, interp_grid()) == pytest.approx(
            env.number_density_N2(z), rel=2e-3)


@pytest.mark.parametrize(("z", "expected"), TABLE_N2)
def test_interpolate_against_us76_table(z, expected):
    """Close to the Table VIII of the US76."""
    assert env.interpolate_number_density(
        z, interp_grid()) == pytest.approx(expected, rel=2e-3)


def test_interpolate_ln_n_is_better_than_n():
    """Interpolating ln(n) beats the linear interpolation of n."""
    grid = interp_grid()
    z = 0.5 * (grid[50, 0] + grid[51, 0])
    exact = env.number_density_N2(z)
    linear = np.interp(z, grid[:, 0], grid[:, 1])
    assert (abs(env.interpolate_number_density(z, grid) - exact)
            < abs(linear - exact))


def test_interpolate_is_positive_and_decreasing():
    """Decreasing with the altitude between and at the nodes."""
    values = [env.interpolate_number_density(z, interp_grid())
              for z in np.linspace(86000, 1000000, 200)]
    assert min(values) > 0
    assert np.all(np.diff(values) < 0)


@pytest.mark.parametrize("height", [88000, 88000.0, np.int64(88000),
                                    np.float32(88000), np.float64(88000)])
def test_interpolate_accepted_height_types(height):
    """int, float and numpy numbers."""
    assert env.interpolate_number_density(
        height, SMALL_GRID) == pytest.approx(1.0e19, rel=1e-6)


def test_interpolate_two_rows_are_enough():
    """The smallest usable grid."""
    assert env.interpolate_number_density(
        88000.0, SMALL_GRID[:2]) == pytest.approx(1.0e19, rel=1e-12)


def test_interpolate_does_not_modify_the_grid():
    """The grid given by the user is left untouched."""
    grid = SMALL_GRID.copy()
    env.interpolate_number_density(88000.0, grid)
    assert np.array_equal(grid, SMALL_GRID)


@pytest.mark.parametrize("bad", [*INVALID_TYPES, None])
def test_interpolate_wrong_height_type_raises(bad):
    """The height must be a single real number."""
    with pytest.raises(TypeError):
        env.interpolate_number_density(bad, SMALL_GRID)


# The grid is not checked by the interpolation: it is supposed to come
# from grid_number_density, which validates the heights. The tests below
# check that such a grid has every property that the interpolation needs.


def assert_usable_grid(grid):
    """Assert the properties that the interpolation relies on."""
    assert isinstance(grid, np.ndarray)
    assert grid.ndim == 2
    assert grid.shape[1] == 2
    assert np.all(np.isfinite(grid))
    assert np.all(grid[:, 1] > 0)
    assert np.all(np.diff(grid[:, 0]) > 0)
    assert grid[0, 0] >= 86000
    assert grid[-1, 0] <= 1000000


def test_interpolate_grid_from_grid_function_is_usable():
    """The reference grid fulfills the assumptions."""
    assert_usable_grid(interp_grid())


def test_interpolate_with_the_optimal_grid():
    """The whole chain: optimal heights, grid, interpolation."""
    grid = env.grid_number_density(optimal_heights(300), "N2")
    assert_usable_grid(grid)
    for z in (86000.0, 91022.0, 100000.0, 250000.0, 1000000.0):
        assert env.interpolate_number_density(
            z, grid) == pytest.approx(env.number_density_N2(z), rel=1e-4)


def test_interpolate_one_row_grid_only_works_at_its_height():
    """grid_number_density accepts a single height."""
    grid = env.grid_number_density(np.array([90000.0]), "N2")
    assert env.interpolate_number_density(
        90000.0, grid) == pytest.approx(grid[0, 1], rel=1e-12)
    with pytest.raises(ValueError, match="interval"):
        env.interpolate_number_density(90000.1, grid)


@pytest.mark.parametrize("heights", [
    [90000.0, 86000.0, 100000.0],       # unsorted
    [86000.0, 86000.0, 100000.0],       # repeated
    [50000.0, 90000.0, 100000.0],       # below the model
    [86000.0, 90000.0, 1100000.0],      # above the model
    [86000.0, np.nan, 100000.0],
    [],
])
def test_interpolate_wrong_heights_are_stopped_at_grid_creation(heights):
    """A grid that would give wrong values cannot be built."""
    with pytest.raises(ValueError, match=r".+"):
        env.grid_number_density(np.array(heights), "N2")


@pytest.mark.parametrize("height", [85999.0, 100000.1, 500000.0, -1.0,
                                    np.inf])
def test_interpolate_height_outside_the_grid_raises(height):
    """No silent extrapolation outside the grid."""
    with pytest.raises(ValueError, match="interval"):
        env.interpolate_number_density(height, SMALL_GRID)


@pytest.mark.parametrize("nan", NAN_VALUES)
def test_interpolate_nan_height_raises(nan):
    """A nan height is refused."""
    with pytest.raises(ValueError, match="nan"):
        env.interpolate_number_density(nan, SMALL_GRID)


# _nb_dens_profile_adj
# It evaluates equation (37) of the US76, the empirical expression for
# the flux term vi/(Di+K) used in the number-density equation (eq 35).


@pytest.mark.parametrize(("height", "expected"), TABLE_7_O_VALUES)
def test_flux_term_atomic_oxygen_between_86_and_97_km(height, expected):
    """Both terms of eq (37) are active for 86 <= Z <= 97 km (US76, p. 5)."""
    assert env._nb_dens_profile_adj(
        height, TABLE_7_O) == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize(("height", "expected"), TABLE_7_O_ABOVE_CUTOFF_VALUES)
def test_flux_term_atomic_oxygen_above_97_km(height, expected):
    """Above 97 km, qi is zero: only the first term of eq (37) remains."""
    assert env._nb_dens_profile_adj(
        height, TABLE_7_O) == pytest.approx(expected, rel=1e-9)


def test_flux_term_qi_cutoff_is_inclusive_and_abrupt():
    """97 km itself still uses the second term; just above, it drops it."""
    at_boundary = env._nb_dens_profile_adj(O_QI_CUTOFF, TABLE_7_O)
    just_above = env._nb_dens_profile_adj(97000.0001, TABLE_7_O)
    assert at_boundary == pytest.approx(-1.6319106255205214e-4, rel=1e-9)
    assert just_above == pytest.approx(-1.631910612359096e-4, rel=1e-9)
    assert at_boundary != pytest.approx(just_above, rel=1e-9)


@pytest.mark.parametrize("coeff", [TABLE_7_O2, TABLE_7_AR, TABLE_7_HE])
def test_flux_term_is_zero_at_86_km_for_species_without_second_term(coeff):
    """Qi and Ui were chosen so vi/(Di+K) is exactly zero at 86 km.

    US76, p. 13: the quantity vi/(Di+K) "becomes zero at exactly 86
    km" for O2, Ar, and He.
    """
    assert env._nb_dens_profile_adj(86000.0, coeff) == 0.0


@pytest.mark.parametrize(("coeff", "height", "expected"),
                          NO_SECOND_TERM_VALUES)
def test_flux_term_matches_us76_for_species_without_second_term(
        coeff, height, expected):
    """Only the first term of eq (37) applies when qi = 0."""
    assert env._nb_dens_profile_adj(
        height, coeff) == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("coeff", [TABLE_7_O2, TABLE_7_AR, TABLE_7_HE])
@pytest.mark.parametrize(
    "height", [86000.0, 90000.0, 150000.0, 500000.0, 1000000.0])
def test_flux_term_never_evaluates_the_unused_ui_and_wi(coeff, height):
    """The values ui and wi are None when qi = 0: must not be touched."""
    env._nb_dens_profile_adj(height, coeff)  # must not raise TypeError


def test_flux_term_atomic_oxygen_peaks_in_magnitude_at_86_km():
    """All six coefficients of O maximize |vi/(Di+K)| at Z = 86 km.

    US76, p. 13: "For atomic oxygen, however, all six of these
    coefficients contribute to maximizing this quantity for Z = 86 km."
    """
    below = abs(env._nb_dens_profile_adj(85500.0, TABLE_7_O))
    at_86_km = abs(env._nb_dens_profile_adj(86000.0, TABLE_7_O))
    above = abs(env._nb_dens_profile_adj(86500.0, TABLE_7_O))
    assert at_86_km > below
    assert at_86_km > above


@pytest.mark.parametrize(
    "coeff", [TABLE_7_O, TABLE_7_O2, TABLE_7_AR, TABLE_7_HE])
def test_flux_term_vanishes_far_from_the_turbopause(coeff):
    """The flux-correction term is negligible at the top of the model."""
    assert abs(env._nb_dens_profile_adj(1000000.0, coeff)) < 1e-10


@pytest.mark.parametrize("coeff", list(env.env_const.table_7.values()))
@pytest.mark.parametrize(
    "height", [86000.0, 90000.0, 97000.0, 150000.0, 500000.0, 1000000.0])
def test_flux_term_runs_for_every_species_of_the_project(coeff, height):
    """The project's own table_7 must not crash the function.

    Regression check for the None values of ui/wi (O2, Ar, He) and for
    the qi cutoff of O, at any height covered by the model.
    """
    assert np.isfinite(env._nb_dens_profile_adj(height, coeff))

# _molecular_diff_coeff

def diffusion_from_the_standard(specie, temperature, density):
    """Eq 8 of the US76, written from the table 6 of the standard."""
    a_i, b_i = TABLE_6_DIFFUSION[specie]
    return a_i / density * (temperature / ICE_POINT) ** b_i


DIFFUSION_SPECIES = ["O", "O2"]


@pytest.mark.parametrize("specie", list(TABLE_6_DIFFUSION))
def test_diffusion_constants_match_table_6(specie):
    """The a_i and b_i of the project are those of the table 6."""
    _, a_i, b_i = env.env_const.table_6[specie]
    assert (a_i, b_i) == TABLE_6_DIFFUSION[specie]


@pytest.mark.parametrize("specie", list(TABLE_3_AIR))
def test_table_3_molecular_weights_and_fractions(specie):
    """The project's table_3 is the table 3 of the standard."""
    assert env.env_const.table_3[specie] == list(TABLE_3_AIR[specie])


def test_table_3_has_no_other_species():
    """Nothing is missing, nothing is added."""
    assert set(env.env_const.table_3) == set(TABLE_3_AIR)


def test_sea_level_molecular_weight():
    """M0 is the mean of table 3 (eq 21), which gives 28.9644 kg/kmol."""
    mean = (sum(m * f for m, f in TABLE_3_AIR.values())
            / sum(f for _, f in TABLE_3_AIR.values()))
    assert env.env_const.M_o == M_SEA_LEVEL
    assert mean == pytest.approx(M_SEA_LEVEL, rel=1e-4)


def test_diffusion_reference_temperature_is_the_ice_point():
    """The 273.15 K of eq 8."""
    assert env.env_const.T_zero == ICE_POINT


@pytest.mark.parametrize("specie", DIFFUSION_SPECIES)
@pytest.mark.parametrize(("height", "temperature", "density"),
                         DIFFUSION_POINTS)
def test_diffusion_matches_eq_8_with_the_standard_tables(
        specie, height, temperature, density):
    """D from the function equals eq 8 fed with the tables of the US76.

    T and n(N2) come from the tables (4 to 5 significant digits).
    """
    expected = diffusion_from_the_standard(specie, temperature, density)
    assert env._molecular_diff_coeff(height, specie) == pytest.approx(
        expected, rel=2e-3)


def test_diffusion_orders_of_magnitude_at_100_km():
    """Hand computation at 100 km: D(O) is about 59 m²/s, D(O2) 41 m²/s."""
    assert env._molecular_diff_coeff(100000.0, "O") == pytest.approx(
        59.0, rel=2e-2)
    assert env._molecular_diff_coeff(100000.0, "O2") == pytest.approx(
        41.0, rel=2e-2)


@pytest.mark.parametrize("height", [86000.0, 100000.0, 150000.0, 700000.0])
def test_diffusion_ratio_of_o_to_o2_is_the_ratio_of_a_i(height):
    """Same gas, same exponent: the ratio only depends on a_i."""
    ratio = (env._molecular_diff_coeff(height, "O")
             / env._molecular_diff_coeff(height, "O2"))
    assert ratio == pytest.approx(6.986e20 / 4.863e20, rel=1e-12)


@pytest.mark.parametrize("specie", DIFFUSION_SPECIES)
def test_diffusion_increases_with_height(specie):
    """D strictly increases with height, as in the fig 1 of the US76."""
    heights = np.linspace(86000.0, 1000000.0, 600)
    values = np.array(
        [env._molecular_diff_coeff(z, specie) for z in heights])
    assert np.all(np.diff(values) > 0)


@pytest.mark.parametrize("specie", DIFFUSION_SPECIES)
@pytest.mark.parametrize("height", [86000.0, 88000.0, 90000.0])
def test_diffusion_is_small_against_eddy_up_to_90_km(specie, height):
    """Fig 1 and page 7: up to 90 km, D is small compared with K."""
    assert env._molecular_diff_coeff(height, specie) < 0.1 * (
        env._eddy_coeff_diff(height))


@pytest.mark.parametrize("specie", DIFFUSION_SPECIES)
def test_diffusion_crosses_eddy_between_100_and_106_km(specie):
    """Fig 1: D is below K at 100 km and above it at 106 km."""
    assert env._molecular_diff_coeff(100000.0, specie) < (
        env._eddy_coeff_diff(100000.0))
    assert env._molecular_diff_coeff(106000.0, specie) > (
        env._eddy_coeff_diff(106000.0))


@pytest.mark.parametrize("specie", DIFFUSION_SPECIES)
def test_diffusion_is_larger_than_eddy_above_115_km(specie):
    """Page 7: above 115 km, K is zero and D takes over."""
    for height in (120000.0, 300000.0, 999999.0):
        assert env._molecular_diff_coeff(height, specie) > (
            env._eddy_coeff_diff(height))


@pytest.mark.parametrize("specie", DIFFUSION_SPECIES)
@pytest.mark.parametrize("height", [86000.0, 100000.0, 1000000.0])
def test_diffusion_is_inversely_proportional_to_the_number_density(
        specie, height, monkeypatch):
    """Doubling the densities of the grid halves D (eq 8)."""
    reference = env._molecular_diff_coeff(height, specie)
    doubled = env.env_const.optimal_grid_N2.copy()
    doubled[:, 1] *= 2.0
    monkeypatch.setattr(env.env_const, "optimal_grid_N2", doubled)
    assert env._molecular_diff_coeff(height, specie) == pytest.approx(
        reference / 2.0, rel=1e-12)


@pytest.mark.parametrize("specie", DIFFUSION_SPECIES)
@pytest.mark.parametrize("height", [
    86000, 100000, 250000.5, np.float32(150000), np.float64(300000),
    np.int64(500000)])
def test_diffusion_accepts_numeric_heights(specie, height):
    """The height may be an int, a float or a numpy number."""
    value = env._molecular_diff_coeff(height, specie)
    assert np.isfinite(value)
    assert value > 0


@pytest.mark.parametrize("specie", DIFFUSION_SPECIES)
def test_diffusion_is_the_same_for_equal_heights_of_different_types(specie):
    """86000 as an int or as a float gives the same value."""
    assert env._molecular_diff_coeff(120000, specie) == pytest.approx(
        env._molecular_diff_coeff(120000.0, specie), rel=1e-12)


@pytest.mark.parametrize("specie", ["N2", "CO2", ""])
def test_diffusion_rejects_species_not_handled(specie):
    """N2 is the background gas: it has no D here, nor the unknown species."""
    with pytest.raises((ValueError, KeyError), match=r".+"):
        env._molecular_diff_coeff(100000.0, specie)


def test_diffusion_of_h_follows_eq_8_with_the_sum_of_the_five_species():
    """H diffuses through N2, O, O2, Ar and He (the standard, page 14).

    Checked at 86 km with the densities of the Table 9.
    """
    total = sum(TABLE_9_AT_86_KM[name]
                for name in ("N2", "O", "O2", "Ar", "He"))
    _, a_i, b_i = env_const.table_6["H"]
    expected = a_i / total * (env.temperature_us76(86000.0)
                              / env_const.T_zero)**b_i
    assert env._molecular_diff_coeff(86000.0, "H") == pytest.approx(
        expected, rel=1e-4)


def test_diffusion_of_h_is_larger_than_the_one_of_the_other_species():
    """H is the lightest: D(H) > D(He) > D(Ar) at 200 km (table 6)."""
    values = {name: env._molecular_diff_coeff(200000.0, name)
              for name in ("H", "He", "Ar", "O2")}
    assert values["H"] > values["He"] > values["Ar"]
    assert values["H"] > values["O2"]


@pytest.mark.parametrize("height", [85999.0, 0.0, -1.0, 1000001.0, 2.0e6])
def test_diffusion_outside_the_model_raises(height):
    """The temperature (or the grid) refuses heights outside 86-1000 km."""
    with pytest.raises(ValueError, match="interval"):
        env._molecular_diff_coeff(height, "O")


@pytest.mark.parametrize("height", NAN_VALUES)
def test_diffusion_nan_height_raises(height):
    """A nan height is refused."""
    with pytest.raises(ValueError, match=r".+"):
        env._molecular_diff_coeff(height, "O")


@pytest.mark.parametrize("specie", ["Ar", "He"])
def test_diffusion_of_argon_and_helium_is_available(specie):
    """Ar and He diffuse through N2 + O + O2: a positive finite value."""
    value = env._molecular_diff_coeff(150000.0, specie)
    assert np.isfinite(value)
    assert value > 0

# _f_eq36

def eddy_from_the_standard(height):
    """Eq 7a, 7b and 7c of the US76 (height in m, K in m²/s)."""
    z_km = height / 1000.0
    if z_km < 95.0:
        return 1.2e2
    if z_km < 115.0:
        return 1.2e2 * np.exp(1.0 - 400.0 / (400.0 - (z_km - 95.0) ** 2))
    return 0.0


def f_from_the_standard(specie, height, temperature, density):
    """Eq 36 of the US76 with alpha_i = 0 (O and O2), from the tables.

    g from eq 17, K from eq 7, D from eq 8, M = M0 up to 100 km and
    M(N2) above.
    """
    g = G_ZERO * (R0 / (R0 + height)) ** 2
    d_i = diffusion_from_the_standard(specie, temperature, density)
    k = eddy_from_the_standard(height)
    m = M_SEA_LEVEL if height <= 100000.0 else TABLE_3_AIR["N2"][0]
    m_i = F_SPECIES_MASSES[specie]
    return (g / (R_STAR * temperature) * d_i / (d_i + k)
            * (m_i + m * k / d_i))


@pytest.mark.parametrize("specie", F_SPECIES)
@pytest.mark.parametrize(("height", "temperature", "density"),
                         DIFFUSION_POINTS)
def test_f_matches_eq_36_with_the_standard_tables(
        specie, height, temperature, density):
    """The function equals eq 36 fed with the US76 tables (rel 2e-3)."""
    expected = f_from_the_standard(specie, height, temperature, density)
    assert env._f_eq36(height, specie) == pytest.approx(expected, rel=2e-3)


@pytest.mark.parametrize("specie", F_SPECIES)
@pytest.mark.parametrize("height", [120000.0, 150000.0, 300000.0, 1000000.0])
def test_f_is_the_barometric_term_above_120_km(specie, height):
    """K = 0 and alpha_i = 0: f = g * Mi / (R* T), diffusive equilibrium."""
    g = G_ZERO * (R0 / (R0 + height)) ** 2
    expected = (g * F_SPECIES_MASSES[specie]
                / (R_STAR * env.temperature_us76(height)))
    assert env._f_eq36(height, specie) == pytest.approx(expected, rel=1e-3)


@pytest.mark.parametrize("specie", F_SPECIES)
@pytest.mark.parametrize("height", [86000.0, 87000.0])
def test_f_is_the_mixed_atmosphere_term_close_to_86_km(specie, height):
    """K >> D: f is close to g * M0 / (R* T), the hydrostatic term."""
    g = G_ZERO * (R0 / (R0 + height)) ** 2
    expected = g * M_SEA_LEVEL / (R_STAR * env.temperature_us76(height))
    assert env._f_eq36(height, specie) == pytest.approx(expected, rel=3e-2)


def test_f_ratio_of_o_to_o2_above_120_km_is_the_ratio_of_masses():
    """The only difference is Mi."""
    for height in (120000.0, 400000.0, 900000.0):
        ratio = env._f_eq36(height, "O") / env._f_eq36(height, "O2")
        assert ratio == pytest.approx(15.999 / 31.9988, rel=1e-9)


@pytest.mark.parametrize("specie", F_SPECIES)
def test_f_jumps_at_100_km_because_m_changes(specie):
    """M goes from M0 to M(N2) at 100 km: f is smaller right above."""
    below = env._f_eq36(100000.0, specie)
    above = env._f_eq36(np.nextafter(100000.0, np.inf), specie)
    assert above < below
    assert above / below == pytest.approx(0.97, abs=0.02)


@pytest.mark.parametrize("specie", F_SPECIES)
def test_f_decreases_with_height(specie):
    """The inverse of the scale height decreases from 92 to 1000 km.

    Between 86 and 91 km, T is constant and D / (D + K) grows, which makes
    f of O2 (heavier than M) rise very slightly: not tested there.
    """
    heights = np.linspace(92000.0, 1000000.0, 600)
    values = np.array([env._f_eq36(z, specie) for z in heights])
    assert np.all(values > 0)
    assert np.all(np.diff(values) < 0)


@pytest.mark.parametrize("specie", F_SPECIES)
def test_f_scale_height_at_86_km_is_about_5_6_km(specie):
    """1 / f is R* T / (g M): about 5.6 km at 86 km (T = 186.87 K)."""
    assert 1.0 / env._f_eq36(86000.0, specie) == pytest.approx(
        5600.0, rel=3e-2)


@pytest.mark.parametrize("specie", F_SPECIES)
@pytest.mark.parametrize("height", [
    86000, 100000, 250000.5, np.float32(150000), np.float64(300000),
    np.int64(500000), 1000000])
def test_f_accepts_numeric_heights(specie, height):
    """The height may be an int, a float or a numpy number."""
    value = env._f_eq36(height, specie)
    assert np.isfinite(value)
    assert value > 0


@pytest.mark.parametrize("specie", F_SPECIES)
def test_f_does_not_depend_on_the_type_of_the_height(specie):
    """The same height as an int or as a float gives the same value."""
    assert env._f_eq36(120000, specie) == pytest.approx(
        env._f_eq36(120000.0, specie), rel=1e-12)


def test_f_rejects_n2():
    """N2 is the background gas: it has no D, so no f."""
    with pytest.raises(ValueError, match="not accepted"):
        env._f_eq36(100000.0, "N2")


def test_f_rejects_h_with_a_key_error():
    """H follows eq 39 and 40, not eq 36: it has no Table 3 or 7 entry.

    The exception is the KeyError of the table lookup, which is accepted.
    """
    with pytest.raises(KeyError):
        env._f_eq36(100000.0, "H")


@pytest.mark.parametrize("height", [85999.0, 0.0, -1.0, 1000001.0, 2.0e6])
def test_f_outside_the_model_raises(height):
    """Below 86 km or above 1000 km, the height is refused."""
    with pytest.raises(ValueError, match="interval"):
        env._f_eq36(height, "O2")


@pytest.mark.parametrize("height", NAN_VALUES)
def test_f_nan_height_raises(height):
    """A nan height is refused."""
    with pytest.raises(ValueError, match=r".+"):
        env._f_eq36(height, "O2")


@pytest.mark.parametrize("specie", ["Ar", "He"])
def test_f_of_argon_and_helium_is_available(specie):
    """Ar and He follow eq 36 too: a positive finite value."""
    value = env._f_eq36(150000.0, specie)
    assert np.isfinite(value)
    assert value > 0


# _number_density

NUMBER_DENSITY_CACHE = {}


def number_density(specie, height):
    """Compute and keep the number density, the integral being slow."""
    key = (specie, height)
    if key not in NUMBER_DENSITY_CACHE:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            NUMBER_DENSITY_CACHE[key] = env._number_density(specie, height)
    return NUMBER_DENSITY_CACHE[key]


@pytest.mark.parametrize(("specie", "column"), [("O", 1), ("O2", 2)])
@pytest.mark.parametrize("row", TABLE_VIII_O_O2)
def test_number_density_matches_table_viii(specie, column, row):
    """The densities of O and O2 are those of the Table VIII (rel 1e-3).

    The table gives four significant digits: its rounding is below 5e-4.
    """
    assert number_density(specie, row[0]) == pytest.approx(
        row[column], rel=1e-3)


@pytest.mark.parametrize("specie", F_SPECIES)
def test_number_density_at_86_km_is_the_boundary_value(specie):
    """At Z7 the integral is zero: n_i,7 of the table 9, with T7 / T = 1.

    T(86 km) of the function and T7 = 186.8673 K differ by 2e-8 (T7 is
    rounded in the standard).
    """
    assert number_density(specie, 86000.0) == pytest.approx(
        TABLE_9_AT_86_KM[specie], rel=1e-6)


@pytest.mark.parametrize("specie", F_SPECIES)
def test_number_density_is_positive_and_finite(specie):
    """A number density is a positive number."""
    for height in np.linspace(86000.0, 1000000.0, 12):
        value = number_density(specie, float(height))
        assert np.isfinite(value)
        assert value > 0


def test_atomic_oxygen_peaks_at_97_km():
    """Page 14: the extra term of O creates a maximum at 97 km."""
    heights = np.arange(94000.0, 100001.0, 500.0)
    values = np.array([number_density("O", float(z)) for z in heights])
    assert heights[np.argmax(values)] == 97000.0


def test_atomic_oxygen_increases_up_to_97_km_then_decreases():
    """O grows from 86 to 97 km, then decreases up to 1000 km."""
    below = [number_density("O", z) for z in (86000.0, 90000.0, 95000.0,
                                              97000.0)]
    above = [number_density("O", z) for z in (97000.0, 100000.0, 120000.0,
                                              200000.0, 500000.0, 1000000.0)]
    assert all(a < b for a, b in zip(below, below[1:], strict=False))
    assert all(a > b for a, b in zip(above, above[1:], strict=False))


def test_molecular_oxygen_decreases_with_height():
    """O2 has no maximum: it decreases from 86 to 1000 km."""
    values = [number_density("O2", float(z))
              for z in np.linspace(86000.0, 1000000.0, 30)]
    assert all(a > b for a, b in zip(values, values[1:], strict=False))


@pytest.mark.parametrize("specie", F_SPECIES)
@pytest.mark.parametrize("height", [97000.0, 100000.0])
def test_number_density_is_continuous_at_the_breakpoints(specie, height):
    """No jump at 97 km (end of the second term of O) and at 100 km (M)."""
    below = env._number_density(specie, height - 1.0)
    above = env._number_density(specie, height + 1.0)
    assert above == pytest.approx(below, rel=1e-3)


def test_atomic_oxygen_becomes_more_abundant_than_n2_between_150_and_200_km():
    """Table VIII: O is below N2 at 150 km and above it at 200 km."""
    assert number_density("O", 150000.0) < env.number_density_N2(150000.0)
    assert number_density("O", 200000.0) > env.number_density_N2(200000.0)


def test_molecular_oxygen_stays_below_n2():
    """O2 never exceeds N2 between 86 and 1000 km (Table VIII)."""
    for height in (86000.0, 100000.0, 150000.0, 300000.0, 1000000.0):
        assert number_density("O2", height) < env.number_density_N2(height)


@pytest.mark.parametrize("specie", F_SPECIES)
@pytest.mark.parametrize("height", [
    86000, 100000, 250000.5, np.float32(150000), np.float64(300000),
    np.int64(500000), 1000000])
def test_number_density_accepts_numeric_heights(specie, height):
    """The height may be an int, a float or a numpy number."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        value = env._number_density(specie, height)
    assert np.isfinite(value)
    assert value > 0


@pytest.mark.parametrize("specie", F_SPECIES)
def test_number_density_does_not_depend_on_the_type_of_the_height(specie):
    """The same height as an int or as a float gives the same value."""
    assert env._number_density(specie, 120000) == pytest.approx(
        number_density(specie, 120000.0), rel=1e-9)


@pytest.mark.parametrize("specie", F_SPECIES)
@pytest.mark.parametrize("height", [
    86000.0, 97000.0, 100000.0, 150000.0, 175000.0, 225000.0, 250000.0,
    400000.0, 700000.0, 1000000.0])
def test_number_density_has_no_integration_warning(specie, height):
    """The integration converges without any warning.

    175, 225 and 250 km used to raise a roundoff warning for O with the
    default tolerances of quad.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        env._number_density(specie, height)


@pytest.mark.parametrize("specie", ["H", "N2"])
def test_number_density_rejects_species_not_handled(specie):
    """H and N2 have their own equations (39 and 38)."""
    with pytest.raises((ValueError, KeyError)):
        env._number_density(specie, 100000.0)


@pytest.mark.parametrize("height", [85999.0, 0.0, -1.0, 1000001.0, 2.0e6])
def test_number_density_outside_the_model_raises(height):
    """Below 86 km or above 1000 km, the height is refused."""
    with pytest.raises(ValueError, match="interval"):
        env._number_density("O2", height)


@pytest.mark.parametrize("height", NAN_VALUES)
def test_number_density_nan_height_raises(height):
    """A nan height is refused."""
    with pytest.raises(ValueError, match=r".+"):
        env._number_density("O2", height)


@pytest.mark.parametrize("specie", ["Ar", "He"])
def test_number_density_of_argon_and_helium_is_available(specie):
    """Ar and He follow eq 35 too: a positive finite value."""
    value = env._number_density(specie, 150000.0)
    assert np.isfinite(value)
    assert value > 0

# optimal_heights_number_density

# optimal_heights_number_density for O and O2
# Article (3DOF_GRILLE_OPTIMALE.md, sections 8 and 10): the error of a linear
# interpolation of L = ln(n) on an interval of width h is h^2 |L''| / 8, so
# the optimal nodes make the integral phi of sqrt(|L''|) grow by the same
# amount on each interval. The error is then (I / (N - 1))^2 / 8 in every
# interval, with I the integral of sqrt(|L''|), and the number of intervals
# of a zone is proportional to its own integral.
# The reference L is computed here on a fine grid (50 m), with the
# integrand of the equation 35 and without any grid of the module.

FINE_STEP = 50.0
FINE_HEIGHTS = np.arange(86000.0, 1000000.0 + 1.0, FINE_STEP)
FINE_L = {}


def fine_l(specie):
    """ln(n) of O or O2 on the fine grid, computed once (eq 35)."""
    if specie not in FINE_L:
        temperature = np.array([env.temperature_us76(z)
                                for z in FINE_HEIGHTS])
        inside = np.array([env._inside_integral_eq35(z, specie)
                           for z in FINE_HEIGHTS])
        integral = integrate.cumulative_trapezoid(
            inside, FINE_HEIGHTS, initial=0.0)
        FINE_L[specie] = np.log(
            env_const.table_9[specie] * env_const.T7 / temperature) - integral
    return FINE_L[specie]


def zone_integral(specie, lower, upper):
    """Integral of sqrt(|L''|) on one zone, from the second differences."""
    start = round((lower - 86000.0) / FINE_STEP)
    stop = round((upper - 86000.0) / FINE_STEP)
    values = fine_l(specie)[start:stop + 1]
    second = (values[2:] - 2 * values[1:-1] + values[:-2]) / FINE_STEP**2
    weights = np.sqrt(np.abs(second))
    return float(np.sum(0.5 * (weights[1:] + weights[:-1])) * FINE_STEP)


def sqrt_curvature_integral(specie):
    """Return the integrals I of the article, zone by zone."""
    limits = ZONE_LIMITS[specie]
    return [zone_integral(specie, a, b)
            for a, b in zip(limits[:-1], limits[1:], strict=True)]


OPTIMAL_HEIGHTS_OTHERS = {}


def optimal_heights_of(specie, nb_points, precision=PRECISION):
    """Optimal heights computed once per set of arguments."""
    key = (specie, nb_points, precision)
    if key not in OPTIMAL_HEIGHTS_OTHERS:
        OPTIMAL_HEIGHTS_OTHERS[key] = env.optimal_heights_number_density(
            nb_points, precision, specie)
    return OPTIMAL_HEIGHTS_OTHERS[key]


def interpolation_errors(specie, heights):
    """Relative error of the linear interpolation of ln(n) at mid-intervals.

    The grid values and the exact values come from the same fine
    reference, so that only the interpolation error is measured.
    """
    values = np.interp(heights, FINE_HEIGHTS, fine_l(specie))
    middles = 0.5 * (heights[:-1] + heights[1:])
    exact = np.interp(middles, FINE_HEIGHTS, fine_l(specie))
    chord = 0.5 * (values[:-1] + values[1:])
    return np.abs(np.exp(chord - exact) - 1)


@pytest.mark.parametrize("specie", ["O", "O2"])
@pytest.mark.parametrize("nb_points", [100, 300, 914])
def test_optimal_heights_species_size_bounds_and_order(specie, nb_points):
    """N strictly increasing heights from 86 to 1000 km."""
    heights = optimal_heights_of(specie, nb_points)
    assert isinstance(heights, np.ndarray)
    assert heights.shape == (nb_points,)
    assert heights[0] == 86000
    assert heights[-1] == 1000000
    assert np.all(np.diff(heights) > 0)


@pytest.mark.parametrize("specie", ["O", "O2"])
@pytest.mark.parametrize("nb_points", [100, 300, 914])
def test_optimal_heights_species_have_a_node_at_each_limit(specie, nb_points):
    """97 km (O only) and 100 km (all): L'' is singular there."""
    heights = optimal_heights_of(specie, nb_points)
    for limit in ZONE_LIMITS[specie][1:-1]:
        assert np.count_nonzero(heights == limit) == 1


def test_optimal_heights_of_o2_have_no_node_forced_at_97_km():
    """The 97 km limit belongs to O: O2 has no reason to keep a node there."""
    assert 97000 not in optimal_heights_of("O2", 300)


@pytest.mark.parametrize("specie", ["O", "O2"])
@pytest.mark.parametrize("nb_points", [150, 300])
def test_optimal_heights_species_intervals_follow_the_zone_integrals(
        specie, nb_points):
    """The intervals of a zone are proportional to its integral.

    Article: the share of a zone is I_zone / sum of the I.
    """
    heights = optimal_heights_of(specie, nb_points)
    integrals = sqrt_curvature_integral(specie)
    limits = ZONE_LIMITS[specie]
    for lower, upper, integral in zip(limits[:-1], limits[1:], integrals,
                                      strict=True):
        count = np.count_nonzero((heights > lower) & (heights <= upper))
        expected = (nb_points - 1) * integral / sum(integrals)
        assert count == pytest.approx(expected, abs=2)


@pytest.mark.parametrize("specie", ["O", "O2"])
@pytest.mark.parametrize("nb_points", [150, 300])
def test_optimal_heights_species_error_is_the_theoretical_minimum(
        specie, nb_points):
    """The error is (I / (N - 1))^2 / 8 in every interval (article).

    The mean is within 5 % of it and the largest is below 1.4 times it.
    """
    errors = interpolation_errors(specie, optimal_heights_of(
        specie, nb_points))
    theory = sum(sqrt_curvature_integral(specie))**2 / (8 * (nb_points - 1)**2)
    assert errors.mean() == pytest.approx(theory, rel=0.05)
    assert np.median(errors) == pytest.approx(theory, rel=0.15)
    assert errors.max() < 1.4 * theory


@pytest.mark.parametrize("specie", ["O", "O2"])
def test_optimal_heights_species_error_decreases_as_one_over_n_squared(
        specie):
    """Doubling the points divides the error by four (article, section 8)."""
    coarse = interpolation_errors(specie, optimal_heights_of(specie, 150))
    fine = interpolation_errors(specie, optimal_heights_of(specie, 299))
    assert coarse.mean() / fine.mean() == pytest.approx(4.0, rel=0.1)


@pytest.mark.parametrize("specie", ["O", "O2"])
@pytest.mark.parametrize(("name", "heights"), [
    ("even", np.linspace(86000.0, 1000000.0, 300)),
    ("geomspace", np.geomspace(86000.0, 1000000.0, 300)),
])
def test_optimal_heights_species_are_better_than_simple_grids(
        specie, name, heights):
    """The maximum error is far lower than with simple spacings."""
    optimal = interpolation_errors(specie, optimal_heights_of(specie, 300))
    other = interpolation_errors(specie, heights)
    assert 5 * optimal.max() < other.max()


@pytest.mark.parametrize("specie", ["O", "O2"])
def test_optimal_heights_species_phi_grows_evenly_in_each_zone(specie):
    """The nodes sit at evenly spaced values of phi (article).

    phi is the integral of sqrt(|L''|).
    """
    nb_points = 300
    heights = optimal_heights_of(specie, nb_points)
    limits = ZONE_LIMITS[specie]
    for lower, upper in zip(limits[:-1], limits[1:], strict=True):
        mesh = round((upper - lower) * PRECISION / 914000)
        phi, mesh_heights = env._operations_on_zone(
            lower, upper, mesh, None, specie)
        nodes = heights[(heights >= lower) & (heights <= upper)]
        steps = np.diff(np.interp(nodes, mesh_heights, phi))
        assert steps.std() / steps.mean() < 0.02


@pytest.mark.parametrize("specie", ["O", "O2"])
def test_zone_integral_of_species_matches_the_second_differences(specie):
    """Phi at the end of a zone is the integral I of sqrt(|L''|).

    The tolerance of 5 % comes from the floor of 1e-12 put on |L''| and from
    the one sided differences at the ends of the zone.
    """
    limits = ZONE_LIMITS[specie]
    for lower, upper in zip(limits[:-1], limits[1:], strict=True):
        mesh = round((upper - lower) * PRECISION / 914000)
        phi, heights = env._operations_on_zone(
            lower, upper, mesh, None, specie)
        assert phi[0] == 0
        assert np.all(np.diff(phi) >= 0)
        assert heights[0] == lower
        assert heights[-1] == upper
        assert phi[-1] == pytest.approx(
            zone_integral(specie, lower, upper), rel=0.05)


@pytest.mark.parametrize("specie", ["O", "O2"])
@pytest.mark.parametrize("height", [90000.0, 93000.0, 105000.0, 112000.0,
                                    200000.0, 500000.0])
def test_lprime_of_species_is_the_derivative_of_ln_n(specie, height):
    """L' = -(f + v / (D + K)) - T'/T is the slope of ln(n) of the eq 35.

    Compared with a centered difference of ln(n) (500 m). The heights avoid
    the layer limits of the temperature (91, 110, 120 km...), where T' jumps,
    and the start of the eddy coefficient decrease (95 km).
    """
    delta = 500.0
    slope = (np.log(env._number_density(specie, height + delta))
             - np.log(env._number_density(specie, height - delta))) \
        / (2 * delta)
    assert env._Lprime_thin_grid(specie, [height], None)[0] == pytest.approx(
        slope, rel=5e-3)


def test_lprime_of_n2_is_the_derivative_of_ln_n():
    """For N2, L' = -(M g / (R* T) + T'/T), with M of the zone."""
    delta = 500.0
    for height, molar_mass in [(90000.0, env_const.M_o),
                               (95000.0, env_const.M_o),
                               (105000.0, env_const.table_3["N2"][0]),
                               (300000.0, env_const.table_3["N2"][0])]:
        slope = (np.log(env.number_density_N2(height + delta))
                 - np.log(env.number_density_N2(height - delta))) \
            / (2 * delta)
        assert env._Lprime_thin_grid("N2", [height], molar_mass)[0] \
            == pytest.approx(slope, rel=5e-3)


@pytest.mark.parametrize("specie", ["O", "O2"])
def test_optimal_heights_species_converge_with_the_mesh(specie):
    """A finer mesh for L'' does not move the nodes much."""
    assert optimal_heights_of(specie, 300) == pytest.approx(
        optimal_heights_of(specie, 300, 40001), abs=150.0)


@pytest.mark.parametrize("specie", ["O", "O2"])
def test_optimal_heights_species_are_deterministic(specie):
    """Two calls give the same heights."""
    assert np.array_equal(
        env.optimal_heights_number_density(300, PRECISION, specie),
        optimal_heights_of(specie, 300))


@pytest.mark.parametrize("specie", ["O", "O2"])
@pytest.mark.parametrize("nb_points", [99, 10, 1, 0, -300])
def test_optimal_heights_species_too_few_points_raise(specie, nb_points):
    """At least 100 points."""
    with pytest.raises(ValueError, match="greater"):
        env.optimal_heights_number_density(nb_points, PRECISION, specie)


@pytest.mark.parametrize("specie", ["O", "O2"])
def test_optimal_heights_species_coarse_mesh_raises(specie):
    """A mesh below 5000 points is refused."""
    with pytest.raises(ValueError, match="greater"):
        env.optimal_heights_number_density(300, 4999, specie)


@pytest.mark.parametrize(("nb_points", "precision"), [
    (300.5, PRECISION), ("300", PRECISION), (None, PRECISION),
    (300, 20001.0), (300, None),
])
def test_optimal_heights_species_wrong_type_raises(nb_points, precision):
    """Both arguments must be integers, whatever the specie."""
    with pytest.raises(TypeError):
        env.optimal_heights_number_density(nb_points, precision, "O")


@pytest.mark.parametrize("specie", ["CO2", "", None])
def test_optimal_heights_unknown_specie_raises(specie):
    """A specie that is not in the model is refused."""
    with pytest.raises((ValueError, KeyError, TypeError)):
        env.optimal_heights_number_density(300, PRECISION, specie)


@pytest.mark.parametrize("specie", ["Ar", "He"])
def test_optimal_heights_of_argon_and_helium_are_available(specie):
    """Ar and He follow eq 35: 100 km is their only limit."""
    heights = env.optimal_heights_number_density(300, PRECISION, specie)
    assert heights.shape == (300,)
    assert np.count_nonzero(heights == 100000) == 1


# Ar and He: number density against the Table VIII

def stored_grid(specie):
    """Grid of the species, as kept in constants.py."""
    return env_const.grid_species[specie]


@pytest.mark.parametrize(("specie", "column"), [("Ar", 1), ("He", 2)])
@pytest.mark.parametrize("row", TABLE_VIII_AR_HE)
def test_number_density_of_ar_and_he_matches_table_viii(specie, column, row):
    """The densities of Ar and He are those of the Table VIII (rel 1e-3)."""
    assert number_density(specie, row[0]) == pytest.approx(
        row[column], rel=1e-3)


@pytest.mark.parametrize(("specie", "column"), [("Ar", 1), ("He", 2)])
@pytest.mark.parametrize("row", TABLE_VIII_AR_HE)
def test_stored_grid_of_ar_and_he_matches_table_viii(specie, column, row):
    """Interpolating the stored grid also gives the table (rel 1e-3)."""
    value = env.interpolate_number_density(row[0], stored_grid(specie))
    assert value == pytest.approx(row[column], rel=1e-3)


def test_grid_species_holds_the_six_species():
    """N2, O, O2, Ar, He and H each have their grid in constants.py."""
    assert set(env_const.grid_species) == {"N2", "O", "O2", "Ar", "He", "H"}


@pytest.mark.parametrize("specie", ["N2", "O", "O2", "Ar", "He", "H"])
def test_grid_species_are_read_only_constants(specie):
    """A grid is a constant: no accidental edit."""
    assert not env_const.grid_species[specie].flags.writeable


@pytest.mark.parametrize("specie", ["Ar", "He"])
def test_stored_grid_of_ar_and_he_is_usable(specie):
    """Properties that the interpolation relies on."""
    grid = stored_grid(specie)
    assert grid.shape == (901, 2)
    assert np.all(np.isfinite(grid))
    assert np.all(grid[:, 1] > 0)
    assert np.all(np.diff(grid[:, 0]) > 0)
    assert grid[0, 0] == 86000
    assert grid[-1, 0] == 1000000
    assert 100000 in grid[:, 0]
    assert grid[0, 1] == pytest.approx(TABLE_9_AT_86_KM[specie], rel=1e-6)


@pytest.mark.parametrize("specie", ["Ar", "He"])
def test_stored_grid_of_ar_and_he_is_up_to_date(specie):
    """The file holds the optimal heights and the densities computed today.

    All the heights are checked, and one density out of 45 (the whole grid
    would take more than a minute).
    """
    grid = stored_grid(specie)
    heights = env.optimal_heights_number_density(901, 20001, specie)
    assert grid[:, 0] == pytest.approx(heights, rel=1e-12)
    for height, value in grid[::45]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            assert value == pytest.approx(
                env._number_density(specie, float(height)), rel=1e-6)


@pytest.mark.parametrize("specie", ["Ar", "He"])
def test_ar_and_he_decrease_with_height(specie):
    """Table VIII: the densities of Ar and He decrease from 86 to 1000 km."""
    values = [number_density(specie, float(z))
              for z in np.linspace(86000.0, 1000000.0, 30)]
    assert all(a > b for a, b in zip(values, values[1:], strict=False))


def test_helium_becomes_more_abundant_than_argon_between_150_and_170_km():
    """Table VIII: Ar is above He at 100 and 150 km, below it at 170 km."""
    for height in (100000.0, 150000.0):
        assert number_density("Ar", height) > number_density("He", height)
    assert number_density("He", 170000.0) > number_density("Ar", 170000.0)


@pytest.mark.parametrize("specie", ["Ar", "He"])
@pytest.mark.parametrize("height", [90000.0, 105000.0, 200000.0, 300000.0])
def test_lprime_of_ar_and_he_is_the_derivative_of_ln_n(specie, height):
    """L' is the slope of ln(n) (eq 35), as for O and O2.

    The heights avoid the limits (86, 100, 115 km), where the centered
    difference crosses a kink or the model bounds.
    """
    delta = 500.0
    slope = (np.log(env._number_density(specie, height + delta))
             - np.log(env._number_density(specie, height - delta))) \
        / (2 * delta)
    assert env._Lprime_thin_grid(specie, [height], None)[0] == pytest.approx(
        slope, rel=5e-3)


@pytest.mark.parametrize("specie", ["Ar", "He"])
def test_diffusion_of_ar_and_he_follows_eq_8_with_the_sum_of_the_densities(
        specie):
    """D = a / (n(N2) + n(O) + n(O2)) * (T / 273.15)^b at 86 km (eq 8)."""
    total = sum(TABLE_9_AT_86_KM[name] for name in ("N2", "O", "O2"))
    _, a_i, b_i = env_const.table_6[specie]
    expected = a_i / total * (env.temperature_us76(86000.0)
                              / env_const.T_zero)**b_i
    assert env._molecular_diff_coeff(86000.0, specie) == pytest.approx(
        expected, rel=1e-4)


# _tau_eq40 and _number_density_H
# Equations 39 and 40 of the US76 (page 14), from Z11 = 500 km.
# tau(Z) = integral from Z11 to Z of g M(H) / (R* T) dZ
# n(H) = [n11 - integral of phi / D(H) (T / T11)^(1 + alpha) exp(tau) dZ]
#        (T11 / T)^(1 + alpha) exp(-tau)

Z11 = 500000.0
HYDROGEN_CACHE = {}


def hydrogen(height):
    """Return n(H), computed once: it is an integral of integrals."""
    if height not in HYDROGEN_CACHE:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            HYDROGEN_CACHE[height] = env._number_density_H(height)
    return HYDROGEN_CACHE[height]


def tau_by_simpson(height, molar_mass=None):
    """Independent value of tau: Simpson rule on 4001 points."""
    molar_mass = env_const.M_H if molar_mass is None else molar_mass
    heights = np.linspace(Z11, height, 4001)
    values = np.array([env._gravitational_acceleration(z) * molar_mass
                       / (env_const.gas_R * env.temperature_us76(z))
                       for z in heights])
    return float(integrate.simpson(values, x=heights))


def test_tau_is_zero_at_z11():
    """The integral starts at 500 km."""
    assert env._tau_eq40(Z11) == 0


@pytest.mark.parametrize("height", [150000.0, 300000.0, 450000.0, 600000.0,
                                    800000.0, 1000000.0])
def test_tau_matches_an_independent_integration(height):
    """Equation 40 with g, T and M(H) integrated by the Simpson rule."""
    assert env._tau_eq40(height) == pytest.approx(
        tau_by_simpson(height), rel=1e-5)


def test_tau_has_the_sign_of_the_height_above_z11():
    """Negative below 500 km (the bounds are swapped), positive above."""
    assert env._tau_eq40(300000.0) < 0
    assert env._tau_eq40(700000.0) > 0


def test_tau_increases_with_the_height():
    """The integrand g M / (R* T) is positive: tau is increasing."""
    values = [env._tau_eq40(float(z))
              for z in np.linspace(150000.0, 1000000.0, 30)]
    assert all(a < b for a, b in zip(values, values[1:], strict=False))


def test_tau_is_proportional_to_the_molar_mass_of_hydrogen(monkeypatch):
    """Doubling M(H) doubles tau."""
    reference = env._tau_eq40(800000.0)
    monkeypatch.setattr(env_const, "M_H", 2 * env_const.M_H)
    assert env._tau_eq40(800000.0) == pytest.approx(2 * reference, rel=1e-5)


def test_tau_order_of_magnitude_above_500_km():
    """About 0.4 up to 1000 km: g M / (R* T) is about 8e-7 m^-1."""
    assert 0.3 < env._tau_eq40(1000000.0) < 0.5


@pytest.mark.parametrize("height", [200000, 600000.0, np.float64(800000)])
def test_tau_accepts_numeric_heights(height):
    """The height may be an int, a float or a numpy number."""
    assert np.isfinite(env._tau_eq40(height))


@pytest.mark.parametrize("row", TABLE_VIII_H)
def test_number_density_h_matches_table_viii(row):
    """H is the Table VIII value (rel 1e-3 up to 500 km, 4e-3 above).

    Above 500 km the standard neglects the integral term of eq 39, which
    weighs 0.18 % at 600 km and 0.30 % at 1000 km, and the implementation
    keeps it: the tolerance covers it.
    """
    height, expected = row
    tolerance = 1e-3 if height <= Z11 else 4e-3
    assert hydrogen(height) == pytest.approx(expected, rel=tolerance)


def test_number_density_h_at_z11_is_the_reference_value():
    """At 500 km the integral and tau are zero: n(H)11 = 8e10 m^-3.

    T(500 km) = 999.235602 K and T11 = 999.2356 K (rounded in the standard):
    the ratio differs from 1 by 1e-9.
    """
    assert env._number_density_H(Z11) == pytest.approx(
        env_const.nH_11, rel=1e-7)


def test_number_density_h_decreases_with_the_height():
    """Table VIII: n(H) decreases from 150 to 1000 km."""
    values = [hydrogen(float(z)) for z in np.linspace(150000.0, 1000000.0, 20)]
    assert all(a > b for a, b in zip(values, values[1:], strict=False))


def test_number_density_h_is_negligible_below_150_km():
    """Page 14: H is not defined below 150 km, it is negligible against N2."""
    assert hydrogen(150000.0) < 1e-4 * env.number_density_N2(150000.0)


@pytest.mark.parametrize("height", [200000.0, 400000.0, 700000.0, 1000000.0])
def test_number_density_h_without_flux_is_the_diffusive_equilibrium(
        height, monkeypatch):
    """With phi = 0 the integral vanishes: n = n11 (T11/T)^(1+a) exp(-tau)."""
    monkeypatch.setattr(env_const, "phi", 0.0)
    alpha = env_const.table_6["H"][0]
    expected = env_const.nH_11 \
        * (env_const.T11 / env.temperature_us76(height))**(1 + alpha) \
        * np.exp(-tau_by_simpson(height))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert env._number_density_H(height) == pytest.approx(
            expected, rel=1e-5)


@pytest.mark.parametrize("height", [250000.0, 400000.0, 700000.0, 1000000.0])
def test_number_density_h_depends_linearly_on_the_flux(height, monkeypatch):
    """n(H) = equilibrium - phi * J: doubling phi doubles the departure."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        monkeypatch.setattr(env_const, "phi", 0.0)
        equilibrium = env._number_density_H(height)
        monkeypatch.setattr(env_const, "phi", 7.2e11)
        single = env._number_density_H(height)
        monkeypatch.setattr(env_const, "phi", 1.44e12)
        double = env._number_density_H(height)
    assert equilibrium - double == pytest.approx(
        2 * (equilibrium - single), rel=1e-4)


def test_number_density_h_flux_lowers_it_above_500_km_and_raises_it_below():
    """The integral term is positive above Z11 and negative below."""
    alpha = env_const.table_6["H"][0]
    for height, sign in ((700000.0, 1), (300000.0, -1)):
        equilibrium = env_const.nH_11 \
            * (env_const.T11 / env.temperature_us76(height))**(1 + alpha) \
            * np.exp(-tau_by_simpson(height))
        assert sign * (equilibrium - hydrogen(height)) > 0


@pytest.mark.parametrize("height", [150000.0, 200000.0, 300000.0, 400000.0,
                                    700000.0, 800000.0, 1000000.0])
def test_number_density_h_has_no_integration_warning(height):
    """The nested integrals converge without any warning."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        env._number_density_H(height)


@pytest.mark.parametrize("height", [200000, np.float64(600000), 1000000])
def test_number_density_h_accepts_numeric_heights(height):
    """The height may be an int, a float or a numpy number."""
    value = hydrogen(height)
    assert np.isfinite(value)
    assert value > 0


# Hydrogen: optimal heights, grid and L'
# Article (3DOF_GRILLE_OPTIMALE.md and 3DOF_DERIVEE_LPRIME_H.md): same
# method as for the other species, with two zones, 150 to 500 km and 500 to
# 1000 km, since H is defined from 150 km (page 14 of the standard) and the
# integral of eq 39 starts at Z11 = 500 km.
# Choices of the implementation checked below: the integral term of eq 39 is
# kept above 500 km, M(H) = 1.00794, and D(H) uses the five species.

H_STEP = 100.0
H_HEIGHTS = np.arange(150000.0, 1000000.0 + 1.0, H_STEP)
H_LIMITS = [150000, 500000, 1000000]
H_NB_POINTS = 100
H_PRECISION = 5000
H_CACHE = {}


def fine_l_hydrogen():
    """Return ln(n(H)) on a 100 m grid, from the equations 39 and 40.

    The two integrals are cumulated on the whole grid and shifted to be zero
    at 500 km, so that no function of the module computing n(H) is used.
    """
    if "L" not in H_CACHE:
        k_z11 = round((500000.0 - H_HEIGHTS[0]) / H_STEP)
        temperature = np.array([env.temperature_us76(z) for z in H_HEIGHTS])
        gravity = np.array([env._gravitational_acceleration(z)
                            for z in H_HEIGHTS])
        diffusion = np.array([env._molecular_diff_coeff(z, "H")
                              for z in H_HEIGHTS])
        beta = 1 + env_const.table_6["H"][0]
        tau = integrate.cumulative_trapezoid(
            gravity * env_const.M_H / (env_const.gas_R * temperature),
            H_HEIGHTS, initial=0.0)
        tau -= tau[k_z11]
        integral = integrate.cumulative_trapezoid(
            env_const.phi / diffusion * (temperature / env_const.T11)**beta
            * np.exp(tau), H_HEIGHTS, initial=0.0)
        integral -= integral[k_z11]
        density = (env_const.nH_11 - integral) \
            * (env_const.T11 / temperature)**beta * np.exp(-tau)
        H_CACHE["L"] = np.log(density)
    return H_CACHE["L"]


def optimal_heights_of_hydrogen():
    """Optimal heights of H, computed once (about 90 s: the minimum mesh)."""
    if "heights" not in H_CACHE:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            H_CACHE["heights"] = env.optimal_heights_number_density(
                H_NB_POINTS, H_PRECISION, "H")
    return H_CACHE["heights"]


def hydrogen_zone_integral(lower, upper):
    """Integral of sqrt(|L''|) on a zone, from the second differences."""
    start = round((lower - H_HEIGHTS[0]) / H_STEP)
    stop = round((upper - H_HEIGHTS[0]) / H_STEP)
    values = fine_l_hydrogen()[start:stop + 1]
    second = (values[2:] - 2 * values[1:-1] + values[:-2]) / H_STEP**2
    weights = np.sqrt(np.abs(second))
    return float(np.sum(0.5 * (weights[1:] + weights[:-1])) * H_STEP)


def hydrogen_interpolation_errors(heights):
    """Relative error of the linear interpolation of ln(n) at mid-intervals."""
    values = np.interp(heights, H_HEIGHTS, fine_l_hydrogen())
    middles = 0.5 * (heights[:-1] + heights[1:])
    exact = np.interp(middles, H_HEIGHTS, fine_l_hydrogen())
    return np.abs(np.exp(0.5 * (values[:-1] + values[1:]) - exact) - 1)


@pytest.mark.parametrize("row", TABLE_VIII_H)
def test_reference_of_hydrogen_matches_table_viii(row):
    """The independent reference used below agrees with the Table VIII.

    Same tolerances as the function: the standard neglects the integral term
    above 500 km, the reference keeps it.
    """
    height, expected = row
    k = round((height - H_HEIGHTS[0]) / H_STEP)
    tolerance = 1e-3 if height <= 500000.0 else 4e-3
    assert np.exp(fine_l_hydrogen()[k]) == pytest.approx(
        expected, rel=tolerance)


def test_hydrogen_domain_starts_at_150_km():
    """Page 14: n(H) is defined from 150 km."""
    assert env_const.lower_bound_H == 150000


def test_molar_mass_of_hydrogen_is_the_atomic_one():
    """No value in the standard: the atomic mass, not H2 (2.01594)."""
    assert pytest.approx(1.00797, abs=1e-4) == env_const.M_H


def test_integral_term_is_kept_above_500_km():
    """The standard neglects it (0.18 % at 600 km, 0.30 % at 1000 km).

    The implementation keeps it, so it differs from the diffusive
    equilibrium by that amount.
    """
    alpha = env_const.table_6["H"][0]
    for height, lowest, highest in ((600000.0, 0.0015, 0.0025),
                                    (1000000.0, 0.0025, 0.0035)):
        equilibrium = env_const.nH_11 \
            * (env_const.T11 / env.temperature_us76(height))**(1 + alpha) \
            * np.exp(-tau_by_simpson(height))
        gap = 1 - hydrogen(height) / equilibrium
        assert lowest < gap < highest


def test_optimal_heights_of_hydrogen_size_bounds_and_order():
    """N strictly increasing heights from 150 to 1000 km."""
    heights = optimal_heights_of_hydrogen()
    assert isinstance(heights, np.ndarray)
    assert heights.shape == (H_NB_POINTS,)
    assert heights[0] == 150000
    assert heights[-1] == 1000000
    assert np.all(np.diff(heights) > 0)


def test_optimal_heights_of_hydrogen_have_a_node_at_500_km():
    """The zones are cut at Z11 = 500 km: it is a node of the grid."""
    assert np.count_nonzero(optimal_heights_of_hydrogen() == 500000) == 1


def test_optimal_heights_of_hydrogen_follow_the_zone_integrals():
    """The intervals of a zone are proportional to its integral (article)."""
    heights = optimal_heights_of_hydrogen()
    integrals = [hydrogen_zone_integral(a, b)
                 for a, b in zip(H_LIMITS[:-1], H_LIMITS[1:], strict=True)]
    for lower, upper, integral in zip(H_LIMITS[:-1], H_LIMITS[1:], integrals,
                                      strict=True):
        count = np.count_nonzero((heights > lower) & (heights <= upper))
        expected = (H_NB_POINTS - 1) * integral / sum(integrals)
        assert count == pytest.approx(expected, abs=2)


def test_optimal_heights_of_hydrogen_error_is_the_theoretical_minimum():
    """The error is (I / (N - 1))^2 / 8 in every interval (article)."""
    errors = hydrogen_interpolation_errors(optimal_heights_of_hydrogen())
    integral = sum(hydrogen_zone_integral(a, b)
                   for a, b in zip(H_LIMITS[:-1], H_LIMITS[1:], strict=True))
    theory = integral**2 / (8 * (H_NB_POINTS - 1)**2)
    assert errors.mean() == pytest.approx(theory, rel=0.1)
    assert errors.max() < 1.5 * theory


@pytest.mark.parametrize(("name", "heights"), [
    ("even", np.linspace(150000.0, 1000000.0, H_NB_POINTS)),
    ("geomspace", np.geomspace(150000.0, 1000000.0, H_NB_POINTS)),
])
def test_optimal_heights_of_hydrogen_are_better_than_simple_grids(
        name, heights):
    """The maximum error is lower than with simple spacings."""
    optimal = hydrogen_interpolation_errors(optimal_heights_of_hydrogen())
    assert 2 * optimal.max() < hydrogen_interpolation_errors(heights).max()


@pytest.mark.parametrize("nb_points", [99, 10, 1, 0, -300])
def test_optimal_heights_of_hydrogen_too_few_points_raise(nb_points):
    """At least 100 points."""
    with pytest.raises(ValueError, match="greater"):
        env.optimal_heights_number_density(nb_points, H_PRECISION, "H")


def test_optimal_heights_of_hydrogen_coarse_mesh_raises():
    """A mesh below 5000 points is refused."""
    with pytest.raises(ValueError, match="greater"):
        env.optimal_heights_number_density(H_NB_POINTS, 4999, "H")


def test_grid_of_hydrogen_matches_table_viii():
    """grid_number_density("H") gives the Table VIII at its heights."""
    heights = np.array([row[0] for row in TABLE_VIII_H])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        grid = env.grid_number_density(heights, "H")
    assert grid.shape == (len(TABLE_VIII_H), 2)
    assert grid[:, 0] == pytest.approx(heights, rel=1e-12)
    for (height, expected), value in zip(TABLE_VIII_H, grid[:, 1],
                                         strict=True):
        tolerance = 1e-3 if height <= 500000.0 else 4e-3
        assert value == pytest.approx(expected, rel=tolerance)


def test_interpolated_grid_of_hydrogen_matches_table_viii():
    """The grid of the optimal heights, interpolated, gives the table.

    The tolerance adds the interpolation error (about 1e-4 with 100 points)
    to the one of the table.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        grid = env.grid_number_density(optimal_heights_of_hydrogen(), "H")
    for height, expected in TABLE_VIII_H:
        tolerance = 1.5e-3 if height <= 500000.0 else 4.5e-3
        assert env.interpolate_number_density(height, grid) == pytest.approx(
            expected, rel=tolerance)


@pytest.mark.parametrize("height", [160000.0, 200000.0, 300000.0, 450000.0,
                                    600000.0, 800000.0, 950000.0])
def test_lprime_of_hydrogen_is_the_derivative_of_ln_n(height):
    """L' = -phi/(D n) - (1 + a) T'/T - g M(H)/(R* T) (eq 39 derived)."""
    delta = 500.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        slope = (np.log(env._number_density_H(height + delta))
                 - np.log(env._number_density_H(height - delta))) \
            / (2 * delta)
        value = env._Lprime_thin_grid("H", [height], None)[0]
    assert value == pytest.approx(slope, rel=1e-3)


@pytest.mark.parametrize("height", [200000.0, 500000.0, 900000.0])
def test_lprime_of_hydrogen_without_flux_is_the_equilibrium_slope(
        height, monkeypatch):
    """With phi = 0 only the thermal and barometric terms remain."""
    monkeypatch.setattr(env_const, "phi", 0.0)
    alpha = env_const.table_6["H"][0]
    expected = -(1 + alpha) * env._temperature_gradient(height) \
        / env.temperature_us76(height) \
        - env._gravitational_acceleration(height) * env_const.M_H \
        / (env_const.gas_R * env.temperature_us76(height))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        value = env._Lprime_thin_grid("H", [height], None)[0]
    assert value == pytest.approx(expected, rel=1e-9)


def test_lprime_of_hydrogen_is_negative_and_continuous_at_500_km():
    """n(H) decreases and L' has no jump at Z11 (zone cut, not a limit)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        values = env._Lprime_thin_grid(
            "H", [150000.0, 300000.0, 499999.0, 500001.0, 700000.0], None)
    assert all(value < 0 for value in values)
    assert values[3] == pytest.approx(values[2], rel=1e-4)


# ---------------------------------------------------------------------------
# _Lprime_thin_grid_pressure
# Equation 33c of the US76: P = k T sum(n_i), so, with w_i = n_i / sum(n_j)
# and L_i = ln(n_i) (3DOF_DERIVEE_LPRIME_PRESSION.md):
#     L'_P = d ln(P) / dZ = T'/T + sum(w_i L_i')
# The reference used below is the finite difference of ln(P) where P is
# computed by the equation 33c with the number densities of each specie
# computed without any grid (N2: eq 38, O, O2, Ar, He: eq 35, H: eq 39).
# ---------------------------------------------------------------------------


def exact_pressure(height):
    """Pressure of the equation 33c, without any grid (reference)."""
    total = env.number_density_N2(height)
    for specie in ("O", "O2", "Ar", "He"):
        total += env._number_density(specie, height)
    if height >= env_const.lower_bound_H:
        total += env._number_density_H(height)
    return env_const.boltzman_k * env.temperature_us76(height) * total


def test_lprime_pressure_returns_one_float_per_height():
    """One value per height, in the same order, all real numbers."""
    values = env._Lprime_thin_grid_pressure(LPRIME_PRESSURE_MIXED)
    assert len(values) == len(LPRIME_PRESSURE_MIXED)
    assert all(np.isfinite(value) for value in values)
    assert all(isinstance(value, float) for value in values)


def test_lprime_pressure_of_an_empty_list_is_empty():
    """No height, no value (and no exception)."""
    assert env._Lprime_thin_grid_pressure([]) == []


@pytest.mark.parametrize("height", LPRIME_PRESSURE_POINTS)
def test_lprime_pressure_is_the_derivative_of_ln_of_the_pressure(height):
    """L'_P against the centred difference of ln(P) of the eq 33c."""
    step = LPRIME_PRESSURE_STEP
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        slope = (np.log(exact_pressure(height + step))
                 - np.log(exact_pressure(height - step))) / (2 * step)
        value = env._Lprime_thin_grid_pressure([height])[0]
    assert value == pytest.approx(slope, rel=5e-4)


@pytest.mark.parametrize(
    ("lower", "upper", "nb_points"),
    [(86000.0, 100000.0, 15),
     (100001.0, 110000.0, 41),
     (110000.0, 120000.0, 41),
     (120000.0, 150000.0, 41),
     (150000.0, 1.0e6, 341)])
def test_lprime_pressure_integrates_to_the_pressure_ratio(
        lower, upper, nb_points):
    """The integral of L'_P gives ln(P(upper) / P(lower)) (eq 33c).

    The segments stop at the kinks of T' (110, 120 km) and at the jump of
    M (100 km), where the trapezoidal rule would not be accurate.
    """
    heights = np.linspace(lower, upper, nb_points)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        values = env._Lprime_thin_grid_pressure(list(heights))
        expected = np.log(exact_pressure(upper) / exact_pressure(lower))
    assert np.trapezoid(values, heights) == pytest.approx(expected, abs=1e-3)


@pytest.mark.parametrize("height", [86000.0, 90000.0, 95000.0])
def test_lprime_pressure_is_hydrostatic_in_the_mixed_region(height):
    """Below 95 km the gases are mixed: L'_P is about -M0 g / (R* T).

    The standard (eq 5) gives d ln(P) / dZ = -M g / (R* T). The gap to M0
    comes from the mean molecular weight, a little under M0 above 86 km,
    and from the flux terms, so the tolerance is 1 %.
    """
    expected = -env._gravitational_acceleration(height) \
        * env_const.M_o / (env_const.gas_R * env.temperature_us76(height))
    value = env._Lprime_thin_grid_pressure([height])[0]
    assert value == pytest.approx(expected, rel=1e-2)


def test_lprime_pressure_is_negative_over_the_whole_domain():
    """The pressure decreases with the altitude from 86 to 1000 km."""
    heights = list(np.linspace(86000.0, 1.0e6, 60))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        values = env._Lprime_thin_grid_pressure(heights)
    assert all(value < 0 for value in values)


def test_lprime_pressure_has_no_jump_where_hydrogen_appears():
    """H is 1e-5 of the total at 150 km: L'_P is continuous there."""
    below, at_limit, above = env._Lprime_thin_grid_pressure(
        [149999.0, 150000.0, 150001.0])
    assert at_limit == pytest.approx(below, rel=1e-4)
    assert above == pytest.approx(at_limit, rel=1e-4)


def test_lprime_pressure_does_not_depend_on_the_other_heights():
    """Each value is the one of the same height computed alone.

    It catches a wrong index between the lists of the species (H starts
    at 150 km, so its list is shorter than the others).
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        together = env._Lprime_thin_grid_pressure(LPRIME_PRESSURE_MIXED)
        alone = [env._Lprime_thin_grid_pressure([height])[0]
                 for height in LPRIME_PRESSURE_MIXED]
    assert together == pytest.approx(alone, rel=1e-12)


# The functions below replace the species L' and the number densities by
# fixed values, to check the structure of the formula only.

def _patch_pressure_inputs(monkeypatch, lprimes, densities, calls=None):
    """Replace _Lprime_thin_grid and interpolate_number_density."""
    def fake_lprime(specie, heights, molar_mass):
        if calls is not None:
            calls.append((specie, list(heights), molar_mass))
        return [lprimes[specie]] * len(heights)

    def fake_density(_height, grid):
        for specie in SPECIES_PRESSURE:
            if grid is env_const.grid_species[specie]:
                return densities[specie]
        raise AssertionError("unknown grid")

    monkeypatch.setattr(env, "_Lprime_thin_grid", fake_lprime)
    monkeypatch.setattr(env, "interpolate_number_density", fake_density)


def test_lprime_pressure_is_the_weighted_mean_plus_the_thermal_term(
        monkeypatch):
    """L'_P = T'/T + sum(w_i L_i') with w_i = n_i / sum(n_j)."""
    height = 300000.0
    lprimes = {"N2": -1e-5, "O2": -2e-5, "O": -3e-5, "He": -4e-5,
               "Ar": -5e-5, "H": -6e-5}
    densities = {"N2": 5.0, "O2": 1.0, "O": 2.0, "He": 1.0, "Ar": 0.5,
                 "H": 0.5}
    _patch_pressure_inputs(monkeypatch, lprimes, densities)
    total = sum(densities.values())
    mean = sum(densities[s] / total * lprimes[s] for s in densities)
    expected = env._temperature_gradient(height) \
        / env.temperature_us76(height) + mean
    assert env._Lprime_thin_grid_pressure([height])[0] \
        == pytest.approx(expected, rel=1e-12)


def test_lprime_pressure_of_identical_species_is_that_slope_plus_thermal(
        monkeypatch):
    """Weights add up to 1: if every L_i' = c, then L'_P = T'/T + c."""
    height = 200000.0
    slope = -3.0e-5
    _patch_pressure_inputs(
        monkeypatch,
        dict.fromkeys(SPECIES_PRESSURE, slope),
        {"N2": 7.0, "O2": 1.0, "O": 3.0, "He": 0.2, "Ar": 0.1, "H": 0.3})
    expected = env._temperature_gradient(height) \
        / env.temperature_us76(height) + slope
    assert env._Lprime_thin_grid_pressure([height])[0] \
        == pytest.approx(expected, rel=1e-12)


def test_lprime_pressure_gives_no_weight_to_hydrogen_below_150_km(
        monkeypatch):
    """Below 150 km H does not exist: it is neither asked nor weighted."""
    height = 120000.0
    calls = []
    lprimes = dict.fromkeys(SPECIES_PRESSURE, -1.0e-5)
    lprimes["H"] = 1.0  # absurd value: it would be seen if it counted
    densities = dict.fromkeys(SPECIES_PRESSURE, 1.0)
    _patch_pressure_inputs(monkeypatch, lprimes, densities, calls)
    expected = env._temperature_gradient(height) \
        / env.temperature_us76(height) - 1.0e-5
    assert env._Lprime_thin_grid_pressure([height])[0] \
        == pytest.approx(expected, rel=1e-12)
    hydrogen_heights = [h for s, hs, _m in calls if s == "H" for h in hs]
    assert all(h >= env_const.lower_bound_H for h in hydrogen_heights)


def test_lprime_pressure_asks_hydrogen_only_from_150_km(monkeypatch):
    """The heights given to the L' of H are the ones from 150 km."""
    calls = []
    _patch_pressure_inputs(
        monkeypatch, dict.fromkeys(SPECIES_PRESSURE, -1.0e-5),
        dict.fromkeys(SPECIES_PRESSURE, 1.0), calls)
    env._Lprime_thin_grid_pressure(LPRIME_PRESSURE_MIXED)
    hydrogen = [hs for s, hs, _m in calls if s == "H"]
    assert hydrogen == [[150000.0, 151000.0, 300000.0, 1.0e6]]


def test_lprime_pressure_uses_m0_up_to_100_km_and_m_n2_above(monkeypatch):
    """Eq 38: M = M0 for Z <= 100 km, M(N2) above (100 km included in M0)."""
    calls = []
    _patch_pressure_inputs(
        monkeypatch, dict.fromkeys(SPECIES_PRESSURE, -1.0e-5),
        dict.fromkeys(SPECIES_PRESSURE, 1.0), calls)
    env._Lprime_thin_grid_pressure(
        [99999.0, 100000.0, 100001.0, 150000.0])
    n2_calls = {m: hs for s, hs, m in calls if s == "N2"}
    assert n2_calls[env_const.M_o] == [99999.0, 100000.0]
    assert n2_calls[env_const.table_3["N2"][0]] == [100001.0, 150000.0]


# ---------------------------------------------------------------------------
# optimal_heights_pressure
# Article (3DOF_GRILLE_OPTIMALE.md): same method as for the species, applied
# to L = ln(P) of the equation 33c. The zones where L' is continuous are
# 86 to 100 km (M = M0, then M(N2)), 100 to 150 km, and 150 to 1000 km (H
# appears). The nodes of the grid sit on 100 and 150 km.
# Two kinds of tests: the algorithm alone, with an analytic L' replacing
# the one of the pressure (fast and exact), and the whole function with
# the real L'_P, compared with a reference built here from a 1 km mesh and
# with the pressure of the equation 33c computed without any grid.
# ---------------------------------------------------------------------------

def _patch_lprime_pressure(monkeypatch, slope):
    """Replace L'_P by an analytic function of the height (m)."""
    def fake(heights):
        return [float(slope(height)) for height in heights]

    monkeypatch.setattr(env, "_Lprime_thin_grid_pressure", fake)


def optimal_heights_of_pressure():
    """Optimal heights of the pressure, computed once (about 90 s)."""
    if "heights" not in P_CACHE:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            P_CACHE["heights"] = env.optimal_heights_pressure(
                P_NB_POINTS, P_PRECISION)
    return P_CACHE["heights"]


def pressure_reference():
    """Splines of L' on a 1 km mesh, one per zone, from L'_P itself.

    The second zone starts 1 m above 100 km, where M is the one of N2 (the
    function takes M0 at exactly 100 km). Returns, for each zone, the
    antiderivative L = ln(P) (up to a constant) and its integral of
    sqrt(|L''|).
    """
    if "zones" not in P_CACHE:
        zones = []
        for lower, upper in zip(P_LIMITS[:-1], P_LIMITS[1:], strict=True):
            start = lower + 1.0 if lower == P_LIMITS[1] else lower
            mesh = np.arange(start, upper + 1.0, 1000.0)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                values = env._Lprime_thin_grid_pressure(list(mesh))
            spline = interpolate.CubicSpline(mesh, values)
            dense = np.linspace(lower, upper, 20 * len(mesh))
            weights = np.sqrt(np.abs(spline(dense, 1)))
            zones.append((spline.antiderivative(),
                          float(np.trapezoid(weights, dense))))
        P_CACHE["zones"] = zones
    return P_CACHE["zones"]


def pressure_zone_integrals():
    """Integral of sqrt(|L''|) of each zone, in the order of P_LIMITS."""
    return [integral for _antiderivative, integral in pressure_reference()]


def pressure_interpolation_errors(heights):
    """Relative error of the interpolation of ln(P) at mid-intervals."""
    zones = pressure_reference()
    errors = []
    for lower, upper in zip(heights[:-1], heights[1:], strict=True):
        middle = 0.5 * (lower + upper)
        index = int(np.searchsorted(P_LIMITS, middle)) - 1
        ln_p = zones[index][0]
        errors.append(abs(np.expm1(
            ln_p(middle) - 0.5 * (ln_p(lower) + ln_p(upper)))))
    return np.array(errors)


def test_optimal_heights_of_pressure_size_bounds_and_order():
    """N strictly increasing heights from 86 to 1000 km."""
    heights = optimal_heights_of_pressure()
    assert isinstance(heights, np.ndarray)
    assert heights.shape == (P_NB_POINTS,)
    assert heights[0] == 86000
    assert heights[-1] == 1000000
    assert np.all(np.diff(heights) > 0)


@pytest.mark.parametrize("limit", [100000, 150000])
def test_optimal_heights_of_pressure_have_nodes_at_the_zone_limits(limit):
    """M changes at 100 km and H appears at 150 km: both are nodes."""
    assert np.count_nonzero(optimal_heights_of_pressure() == limit) == 1


def test_optimal_heights_of_pressure_follow_the_zone_integrals():
    """The intervals of a zone are proportional to its integral (article)."""
    heights = optimal_heights_of_pressure()
    integrals = pressure_zone_integrals()
    for lower, upper, integral in zip(P_LIMITS[:-1], P_LIMITS[1:], integrals,
                                      strict=True):
        count = np.count_nonzero((heights > lower) & (heights <= upper))
        expected = (P_NB_POINTS - 1) * integral / sum(integrals)
        assert count == pytest.approx(expected, abs=2)


def test_optimal_heights_of_pressure_error_is_the_theoretical_minimum():
    """The error is (I / (N - 1))^2 / 8 in every interval (article)."""
    errors = pressure_interpolation_errors(optimal_heights_of_pressure())
    theory = sum(pressure_zone_integrals())**2 \
        / (8 * (P_NB_POINTS - 1)**2)
    assert errors.mean() == pytest.approx(theory, rel=0.1)
    assert errors.max() < 1.5 * theory


@pytest.mark.parametrize(("name", "heights"), [
    ("even", np.linspace(86000.0, 1000000.0, P_NB_POINTS)),
    ("geomspace", np.geomspace(86000.0, 1000000.0, P_NB_POINTS)),
])
def test_optimal_heights_of_pressure_are_better_than_simple_grids(
        name, heights):
    """The maximum error is lower than with simple spacings."""
    optimal = pressure_interpolation_errors(optimal_heights_of_pressure())
    assert 2 * optimal.max() < pressure_interpolation_errors(heights).max()


def test_optimal_heights_of_pressure_error_with_the_exact_pressure():
    """Interpolating ln(P) of the eq 33c itself: same error as the theory.

    The pressure is computed without any grid at the nodes and at the
    middle of 20 intervals spread over the domain.
    """
    heights = optimal_heights_of_pressure()
    theory = sum(pressure_zone_integrals())**2 \
        / (8 * (P_NB_POINTS - 1)**2)
    errors = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for k in np.linspace(0, P_NB_POINTS - 2, 20).astype(int):
            lower, upper = heights[k], heights[k + 1]
            middle = 0.5 * (lower + upper)
            errors.append(abs(np.expm1(
                np.log(exact_pressure(middle))
                - 0.5 * (np.log(exact_pressure(lower))
                         + np.log(exact_pressure(upper))))))
    assert max(errors) < 2 * theory


@pytest.mark.parametrize("nb_points", [99, 10, 1, 0, -300])
def test_optimal_heights_of_pressure_too_few_points_raise(nb_points):
    """At least 100 points."""
    with pytest.raises(ValueError, match="greater"):
        env.optimal_heights_pressure(nb_points, P_PRECISION)


@pytest.mark.parametrize("precision", [4999, 100, 0, -5000])
def test_optimal_heights_of_pressure_coarse_mesh_raises(precision):
    """A mesh below 5000 points is refused."""
    with pytest.raises(ValueError, match="greater"):
        env.optimal_heights_pressure(P_NB_POINTS, precision)


@pytest.mark.parametrize("bad", ["300", 300.5, None, [300], True])
def test_optimal_heights_of_pressure_wrong_type_raises(bad):
    """Both arguments are integers."""
    with pytest.raises(TypeError):
        env.optimal_heights_pressure(bad, P_PRECISION)
    with pytest.raises(TypeError):
        env.optimal_heights_pressure(P_NB_POINTS, bad)


# The tests below replace L'_P by an analytic function: they check the
# algorithm (zones, weights, inversion) and run instantly.

def test_algorithm_with_a_constant_curvature_gives_even_nodes(monkeypatch):
    """L'' constant: sqrt|L''| constant, so the nodes are evenly spaced.

    With 915 points the 914 intervals are 1 km wide, 14 + 50 + 850 per zone.
    """
    _patch_lprime_pressure(monkeypatch, lambda z: -1.0e-9 * z)
    heights = env.optimal_heights_pressure(915, 5000)
    assert heights == pytest.approx(np.arange(86000.0, 1000001.0, 1000.0),
                                    abs=1e-6)


def test_algorithm_equalises_the_integral_of_sqrt_of_the_curvature(
        monkeypatch):
    """L'' = -2 c z: phi = z^1.5, equal steps in z^1.5 inside each zone."""
    _patch_lprime_pressure(monkeypatch, lambda z: -1.0e-12 * z**2)
    heights = env.optimal_heights_pressure(400, 5000)
    for lower, upper in zip(P_LIMITS[:-1], P_LIMITS[1:], strict=True):
        zone = heights[(heights >= lower) & (heights <= upper)]
        steps = np.diff(zone**1.5)
        assert steps == pytest.approx(steps.mean(), rel=1e-2)


def test_algorithm_gives_more_nodes_where_the_curvature_is_larger(
        monkeypatch):
    """The nodes are denser where |L''| is large (here, at high altitude)."""
    _patch_lprime_pressure(monkeypatch, lambda z: -1.0e-12 * z**2)
    heights = env.optimal_heights_pressure(400, 5000)
    zone = heights[(heights >= 150000.0)]
    steps = np.diff(zone)
    assert steps[0] > steps[-1]


def test_algorithm_computes_each_zone_on_its_own_mesh(monkeypatch):
    """L'_P is never asked on a mesh crossing 100 or 150 km.

    M changes at 100 km and H appears at 150 km: L' is not continuous
    there, so the second derivative must not mix the two sides.
    """
    calls = []

    def fake(heights):
        calls.append(np.array(heights, dtype=float))
        return [-1.0e-9 * height for height in heights]

    monkeypatch.setattr(env, "_Lprime_thin_grid_pressure", fake)
    env.optimal_heights_pressure(300, 5000)
    assert len(calls) == 3
    for (lower, upper), mesh in zip(
            zip(P_LIMITS[:-1], P_LIMITS[1:], strict=True), calls,
            strict=True):
        assert mesh.min() == pytest.approx(lower)
        assert mesh.max() == pytest.approx(upper)


def test_algorithm_spreads_the_mesh_in_proportion_to_the_zone_widths(
        monkeypatch):
    """The 5000 mesh points are shared by width: 14, 50 and 850 km."""
    sizes = []

    def fake(heights):
        sizes.append(len(heights))
        return [-1.0e-9 * height for height in heights]

    monkeypatch.setattr(env, "_Lprime_thin_grid_pressure", fake)
    env.optimal_heights_pressure(300, 5000)
    assert sizes == pytest.approx([77, 274, 4649], abs=1)


# ---------------------------------------------------------------------------
# _pressure_grid
# Equation 33c of the US76: P = k T sum(n_i) for Z = 86 to 1000 km, with the
# number densities of N2, O, O2, Ar, He computed without any grid and H from
# 150 km only (page 14). The values are compared with the Table I of the
# standard (geometric altitude, metric units, pages 68 to 73).
# ---------------------------------------------------------------------------

def _pressure(height):
    """Pressure at one height, from _pressure_grid (Pa)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(env._pressure_grid(np.array([height]))[0, 1])


@pytest.mark.parametrize(("height", "expected"),
                         TABLE_I_PRESSURES_ABOVE_86_KM)
def test_pressure_grid_matches_table_i(height, expected):
    """P of the eq 33c agrees with the Table I (five digits, 1e-3 margin)."""
    assert _pressure(height) == pytest.approx(expected, rel=1e-3)


def test_pressure_grid_has_one_row_per_height_with_heights_and_pressures():
    """Columns: the heights given (same order), then the pressures (Pa)."""
    heights = np.array([200000.0, 90000.0, 500000.0, 120000.0, 150000.0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        grid = env._pressure_grid(heights)
    assert isinstance(grid, np.ndarray)
    assert grid.shape == (len(heights), 2)
    assert grid[:, 0] == pytest.approx(heights, rel=1e-15)
    assert np.all(grid[:, 1] > 0)


@pytest.mark.parametrize("height", [86000.0, 99000.0, 130000.0, 150000.0,
                                    400000.0, 1000000.0])
def test_pressure_grid_is_k_t_times_the_sum_of_the_number_densities(height):
    """P = k T (n(N2) + n(O) + n(O2) + n(Ar) + n(He) + n(H))."""
    total = env.number_density_N2(height)
    for specie in ("O", "O2", "Ar", "He"):
        total += env._number_density(specie, height)
    if height >= env_const.lower_bound_H:
        total += env._number_density_H(height)
    expected = env_const.boltzman_k * env.temperature_us76(height) * total
    assert _pressure(height) == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("height", [86000.0, 100000.0, 120000.0, 149999.0])
def test_pressure_grid_ignores_hydrogen_below_150_km(height, monkeypatch):
    """H is defined from 150 km only: no hydrogen below, whatever it gives."""
    reference = _pressure(height)
    monkeypatch.setattr(env, "_number_density_H", lambda _height: 1.0e30)
    assert _pressure(height) == pytest.approx(reference, rel=1e-12)


@pytest.mark.parametrize("height", [150000.0, 300000.0, 1000000.0])
def test_pressure_grid_counts_hydrogen_from_150_km(height, monkeypatch):
    """At 150 km and above, H is part of the sum (a huge n(H) is seen)."""
    reference = _pressure(height)
    monkeypatch.setattr(env, "_number_density_H", lambda _height: 1.0e30)
    assert _pressure(height) > 1.0e3 * reference


def test_pressure_grid_adds_the_partial_pressure_of_hydrogen(monkeypatch):
    """The gap with and without H is exactly k T n(H) (Dalton's law)."""
    height = 400000.0
    n_hydrogen = 2.0e10
    monkeypatch.setattr(env, "_number_density_H", lambda _height: 0.0)
    without_hydrogen = _pressure(height)
    monkeypatch.setattr(env, "_number_density_H",
                        lambda _height: n_hydrogen)
    gap = _pressure(height) - without_hydrogen
    expected = env_const.boltzman_k * env.temperature_us76(height) \
        * n_hydrogen
    assert gap == pytest.approx(expected, rel=1e-6)


def test_pressure_grid_decreases_with_the_height():
    """The pressure decreases from 86 to 1000 km."""
    heights = np.geomspace(86000.0, 1000000.0, 25)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pressures = env._pressure_grid(heights)[:, 1]
    assert np.all(np.diff(pressures) < 0)


def test_pressure_grid_is_continuous_where_hydrogen_appears():
    """H is about 1e-5 of the total at 150 km: the jump of ln(P) is tiny.

    Across 2 m, ln(P) changes by L'_P * 2 plus the small step of n(H).
    """
    slope = env._Lprime_thin_grid_pressure([150000.0])[0]
    jump = np.log(_pressure(150001.0) / _pressure(149999.0)) - slope * 2.0
    assert abs(jump) < 2e-5

def test_pressure_grid_keeps_the_order_of_the_heights():
    """Each row belongs to its own height, whatever the order given."""
    heights = np.array([300000.0, 100000.0, 1000000.0, 100000.0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        grid = env._pressure_grid(heights)
    assert grid[:, 0].tolist() == heights.tolist()
    assert grid[1, 1] == pytest.approx(grid[3, 1], rel=1e-15)
    assert grid[1, 1] > grid[0, 1] > grid[2, 1]


def test_pressure_grid_does_not_change_the_heights_given():
    """The array of the caller is not modified."""
    heights = np.array([86000.0, 200000.0, 1000000.0])
    copy = heights.copy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        env._pressure_grid(heights)
    assert heights.tolist() == copy.tolist()


def test_pressure_grid_is_reproducible():
    """Same heights, same pressures to the last bit (a grid is stored)."""
    heights = np.array([86000.0, 250000.0, 700000.0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        first = env._pressure_grid(heights)
        second = env._pressure_grid(heights)
    assert first.tolist() == second.tolist()


def test_pressure_grid_accepts_a_list_of_heights():
    """A list works as well as an array."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from_list = env._pressure_grid([100000.0, 200000.0])
        from_array = env._pressure_grid(np.array([100000.0, 200000.0]))
    assert from_list.tolist() == from_array.tolist()


@pytest.mark.parametrize("height", [85999.0, 0.0, 1000001.0, 2.0e6])
def test_pressure_grid_refuses_heights_out_of_the_domain(height):
    """The equation 33c is used from 86 to 1000 km only."""
    with pytest.raises(ValueError, match="not in"):
        env._pressure_grid(np.array([height]))


# ---------------------------------------------------------------------------
# _interpolate_pressure_1000km
# Linear interpolation of ln(P) on the pressure grid (optimal heights of
# optimal_heights_pressure, pressure of the equation 33c), from 86 to 1000
# km. The grid is read here from its .npy file in dof_3/data.
# ---------------------------------------------------------------------------

PRESSURE_GRID_FILE = "optimal_pressure_grid_901_20001.npy"

# A small hand-made grid: the expected values are easy to compute.
SMALL_PRESSURE_GRID = np.array([[86000.0, 1.0], [90000.0, 1.0e-2],
                                [100000.0, 1.0e-4]])

# Heights away from the nodes, on both sides of 100 and 150 km.
PRESSURE_INTERPOLATION_HEIGHTS = [86123.0, 91022.0, 99999.0, 100001.0,
                                  120500.0, 149999.0, 150001.0, 200123.0,
                                  333333.0, 546253.15, 777777.0, 999999.0]


def stored_pressure_grid():
    """Read the pressure grid stored in dof_3/data (once)."""
    if "pressure_grid" not in P_CACHE:
        path = Path(env_const.__file__).parent / "data" / PRESSURE_GRID_FILE
        grid = np.load(path)
        grid.flags.writeable = False
        P_CACHE["pressure_grid"] = grid
    return P_CACHE["pressure_grid"]


def test_stored_pressure_grid_is_usable():
    """The properties that the interpolation relies on."""
    grid = stored_pressure_grid()
    assert grid.shape == (901, 2)
    assert np.all(np.isfinite(grid))
    assert np.all(grid[:, 1] > 0)
    assert np.all(np.diff(grid[:, 0]) > 0)
    assert np.all(np.diff(grid[:, 1]) < 0)
    assert grid[0, 0] == 86000
    assert grid[-1, 0] == 1000000


def test_stored_pressure_grid_has_nodes_where_the_zones_are_cut():
    """100 km (change of M) and 150 km (H appears) are nodes."""
    heights = stored_pressure_grid()[:, 0]
    assert np.count_nonzero(heights == 100000) == 1
    assert np.count_nonzero(heights == 150000) == 1


def test_stored_pressure_grid_shares_its_intervals_among_the_zones():
    """Optimal heights: 37, 276 and 587 intervals (same as the function)."""
    heights = stored_pressure_grid()[:, 0]
    counts = [np.count_nonzero((heights > lower) & (heights <= upper))
              for lower, upper in zip(P_LIMITS[:-1], P_LIMITS[1:],
                                      strict=True)]
    assert counts == pytest.approx([37, 276, 587], abs=2)


@pytest.mark.parametrize("index", [0, 1, 36, 37, 313, 314, 500, 899, 900])
def test_interpolate_pressure_is_exact_at_the_nodes(index):
    """At a node, the pressure of the grid is returned."""
    height, pressure = stored_pressure_grid()[index]
    assert env._interpolate_pressure_1000km(
        height, stored_pressure_grid()) == pytest.approx(pressure, rel=1e-12)


@pytest.mark.parametrize(("height", "expected"), [
    (88000.0, 1.0e-1),                  # middle: geometric mean
    (87000.0, 10**-0.5),                # a quarter
    (95000.0, 1.0e-3),
])
def test_interpolate_pressure_is_linear_in_ln_p(height, expected):
    """Between two nodes, ln(P) is linear."""
    assert env._interpolate_pressure_1000km(
        height, SMALL_PRESSURE_GRID) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("height", PRESSURE_INTERPOLATION_HEIGHTS)
def test_interpolate_pressure_against_the_equation_33c(height):
    """Close to the pressure computed without any grid (1.3e-5 expected)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        expected = exact_pressure(height)
    assert env._interpolate_pressure_1000km(
        height, stored_pressure_grid()) == pytest.approx(expected, rel=5e-5)


@pytest.mark.parametrize(("height", "expected"),
                         TABLE_I_PRESSURES_ABOVE_86_KM)
def test_interpolate_pressure_against_table_i(height, expected):
    """Close to the Table I of the US76 (five digits, 1e-3 margin)."""
    assert env._interpolate_pressure_1000km(
        height, stored_pressure_grid()) == pytest.approx(expected, rel=1e-3)


def test_interpolate_pressure_error_between_the_nodes_is_small():
    """Mid-interval error against the eq 33c on 15 intervals: below 5e-5."""
    grid = stored_pressure_grid()
    errors = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for k in np.linspace(0, len(grid) - 2, 15).astype(int):
            middle = 0.5 * (grid[k, 0] + grid[k + 1, 0])
            errors.append(abs(env._interpolate_pressure_1000km(middle, grid)
                              / exact_pressure(middle) - 1))
    assert max(errors) < 5e-5


def test_interpolate_pressure_ln_p_is_better_than_p():
    """Interpolating ln(P) beats the linear interpolation of P."""
    grid = stored_pressure_grid()
    middle = 0.5 * (grid[100, 0] + grid[101, 0])
    exact = exact_pressure(middle)
    linear = np.interp(middle, grid[:, 0], grid[:, 1])
    assert abs(env._interpolate_pressure_1000km(middle, grid) - exact) \
        < abs(linear - exact)


def test_interpolate_pressure_is_positive_and_decreasing():
    """Decreasing with the altitude, between and at the nodes."""
    values = [env._interpolate_pressure_1000km(z, stored_pressure_grid())
              for z in np.linspace(86000.0, 1000000.0, 500)]
    assert min(values) > 0
    assert np.all(np.diff(values) < 0)


@pytest.mark.parametrize("index", [10, 200, 600])
def test_interpolate_pressure_is_continuous_across_a_node(index):
    """No jump when crossing a node."""
    height = stored_pressure_grid()[index, 0]
    grid = stored_pressure_grid()
    below = env._interpolate_pressure_1000km(height - 1e-6, grid)
    above = env._interpolate_pressure_1000km(height + 1e-6, grid)
    assert below == pytest.approx(above, rel=1e-9)


@pytest.mark.parametrize("height", [88000, 88000.0, np.int64(88000),
                                    np.float32(88000), np.float64(88000)])
def test_interpolate_pressure_accepted_height_types(height):
    """int, float and numpy numbers."""
    assert env._interpolate_pressure_1000km(
        height, SMALL_PRESSURE_GRID) == pytest.approx(1.0e-1, rel=1e-6)


def test_interpolate_pressure_returns_a_real_number():
    """A single number, not an array."""
    value = env._interpolate_pressure_1000km(
        150000.0, stored_pressure_grid())
    assert np.ndim(value) == 0
    assert np.isfinite(value)


def test_interpolate_pressure_two_rows_are_enough():
    """The smallest usable grid."""
    assert env._interpolate_pressure_1000km(
        88000.0, SMALL_PRESSURE_GRID[:2]) == pytest.approx(1.0e-1, rel=1e-12)


def test_interpolate_pressure_does_not_modify_the_grid():
    """The grid given by the user is left untouched."""
    grid = SMALL_PRESSURE_GRID.copy()
    env._interpolate_pressure_1000km(88000.0, grid)
    assert np.array_equal(grid, SMALL_PRESSURE_GRID)


def test_interpolate_pressure_works_on_a_read_only_grid():
    """The stored grid is read-only: the function must not write in it."""
    grid = stored_pressure_grid()
    assert not grid.flags.writeable
    assert env._interpolate_pressure_1000km(120000.0, grid) > 0


# The checkings are made by pressure_us76 only, for the execution time:
# _interpolate_pressure_1000km assumes a valid height and a valid grid.
# The cases below are given to pressure_us76, the public function.

@pytest.mark.parametrize("bad", [*INVALID_TYPES, None])
def test_pressure_us76_wrong_height_type_raises(bad):
    """The height must be a single real number."""
    with pytest.raises(TypeError):
        env.pressure_us76(bad)


@pytest.mark.parametrize("height", [-1.0, -0.001, 1000001.0, 2.0e6, np.inf])
def test_pressure_us76_height_outside_the_model_raises(height):
    """The model covers 0 to 1000 km: no silent clamping at the edges."""
    with pytest.raises(ValueError, match="interval"):
        env.pressure_us76(height)


@pytest.mark.parametrize("nan", NAN_VALUES)
def test_pressure_us76_nan_height_raises(nan):
    """A nan height is refused."""
    with pytest.raises(ValueError, match="interval"):
        env.pressure_us76(nan)


@pytest.mark.parametrize(("height", "expected"),
                         [*TABLE_PRESSURES,
                          *[row for row in TABLE_I_PRESSURES_ABOVE_86_KM
                            if row[0] > 86000.0]])
def test_pressure_us76_matches_table_i_from_0_to_1000_km(height, expected):
    """The whole model against the Table I (five digits, 1e-3 margin)."""
    assert env.pressure_us76(height) == pytest.approx(expected, rel=1e-3)


def test_pressure_us76_uses_the_layers_up_to_86_km_included(monkeypatch):
    """Z <= 86 km: equations 33a and 33b; above: the pressure grid."""
    monkeypatch.setattr(env, "_pressure_86km", lambda _z: -1.0)
    monkeypatch.setattr(env, "_interpolate_pressure_1000km",
                        lambda _z, _grid: -2.0)
    assert env.pressure_us76(0.0) == -1.0
    assert env.pressure_us76(86000.0) == -1.0
    assert env.pressure_us76(86000.5) == -2.0
    assert env.pressure_us76(1000000.0) == -2.0


def test_pressure_us76_is_continuous_at_86_km():
    """The two methods of the standard agree to 2e-5 at 86 km."""
    below = env.pressure_us76(86000.0)
    above = env.pressure_us76(86000.001)
    assert above == pytest.approx(below, rel=2e-5)


def test_pressure_us76_decreases_with_the_height():
    """The pressure decreases from the ground to 1000 km."""
    values = [env.pressure_us76(z) for z in np.linspace(0.0, 1.0e6, 400)]
    assert np.all(np.diff(values) < 0)
