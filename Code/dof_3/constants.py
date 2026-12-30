#!/usr/bin/env python3
"""Constants used for the 3-DOF simulation.

Author: Adrien Delmas
Date: 15/12/2026
Description: The constants here are for the different models and
             therefore, one constant can have different values for
             different models.
"""

from pathlib import Path

import numpy as np

#=======================
#         US76
#=======================

# Category I
boltzman_k = 1.380622E-23 # Nm/K
table_3 = {
#   "specie": [molecular weight, fractionnal volume] at sea level dry air
    "N2":  [28.0134, 0.78084],      # kg/kmol, dimensionless
    "O2":  [31.9988, 0.209476],     # kg/kmol, dimensionless
    "Ar":  [39.948, 0.00934],       # kg/kmol, dimensionless
    "CO2": [44.00995, 0.000314],    # kg/kmol, dimensionless
    "Ne":  [20.183, 0.00001818],    # kg/kmol, dimensionless
    "He":  [4.0026, 0.00000524],    # kg/kmol, dimensionless
    "Kr":  [83.80, 0.00000114],     # kg/kmol, dimensionless
    "Xe":  [131.30, 0.000000087],   # kg/kmol, dimensionless
    "CH4": [16.04303, 0.000002],    # kg/kmol, dimensionless
    "H2":  [2.01594, 0.0000005]     # kg/kmol, dimensionless
}
M_O = 15.999 # kg/kmol, it cames from
# https://www.ciaaw.org/abridged-atomic-weights.htm
avogadro_Na = 6.022169e26 # kmol^-1
gas_R = 8.31432e3 # Nm/(kmol*K)

# Category II
g_o = 9.80665 # m/s²
g_o_prime = 9.80665 # m²/(s²*m)
geopotential_heights = {
    0: -0.0065,     # H0 (m), LM0 (K/m)
    11000: 0.0,     # H1 (m), LM1 (K/m)
    20000: 0.0010,  # H2 (m), LM2 (K/m)
    32000: 0.0028,  # H3 (m), LM3 (K/m)
    47000: 0.0000,  # H4 (m), LM4 (K/m)
    51000: -0.0028, # H5 (m), LM5 (K/m)
    71000: -0.0020, # H6 (m), LM6 (K/m)
    84852: None     # H7 (m)
}
Po = 1.013250e5 # N/m²
ro = 6356766 # m
To = 288.15 # K
S = 110.4 # K, Sutherland constant
beta = 1.458E-6 # kg/(s*m*K^0.5), dynamic viscosity constant
gamma = 1.400 # dimensionless, ratio of specific heat of air
sigma = 3.65E-10 # m, mean effective collision diameter of molecules

# Category III
nH_11 = 8.0e10 # Number density of H at 500km, in m**{-3}
phi = 7.2e11 # Vertical flux of H, in m**{-2}.s**{-1}

# Reference levels of the four segments of the temperature-height profile
# between 86 and 1000km (Table 5)
table_5 = [
    [86000, 0.0],    # Z7 (m) L_k7 (K/m)
    [91000, None],   # Z8 (m)
    [110000, 0.012], # Z9 (m) L_k9 (K/m)
    [120000, None],  # Z10 (m)
    [500000, None],  # Z11 (m)
    [1000000, None]  # Z12 (m)
]

#=======================
#      TEMPERATURE
#=======================

# Tmb
molecular_scale_temperature = [
    288.15,  # Tm0 (K)
    216.65,  # Tm1 (K)
    216.65,  # Tm2 (K)
    228.65,  # Tm3 (K)
    270.65,  # Tm4 (K)
    270.65,  # Tm5 (K)
    214.65,  # Tm6 (K)
    186.946  # Tm7 (K)
]

# Constants for the ellipse temperature layer
Tc = 263.1905 # K
A = -76.3232  # K
a = -19942.9  # m

# Constants for the positive gradient temperature layer
T7 = 186.8673 # in Kelvin
T9 = 240.0  # in Kelvin
T10 = 360.0 # in Kelvin
T11 = 999.2356 # in Kelvin

# Constants for the exponential temperature layer
lambda_exptemp = 0.00001875 # L_k9 / (T_inf - T_10) = 0.012 / (1000 - 360)
T_inf = 1000.0  # K
T_zero = 273.15

#=======================
#       PRESSURE
#=======================

P_b = [
    101325.0, # P0 (N/m²)
    22632.06397346291,  # P1 (N/m²)
    5474.8886696777745, # P2 (N/m²)
    868.0186847552279,  # P3 (N/m²)
    110.90630555496608, # P4 (N/m²)
    66.93887311868738,  # P5 (N/m²)
    3.956420428040732   # P6 (N/m²)
]
M_o = 28.9644 # Average molar mass of air at sea level (kg/kmol)
eddy_diff_coef_regions = [
    86000,  # meters
    95000,  # meters
    115000, # meters
    1000000 # meters
]
# A set of species dependent, thermal diffusion coefficients and two other
# sets of species dependent constants.
table_6 = {
#   "Specie": [alpha_i, a_i, b_i]
    "N2": [0.00, None, None],
    "O": [0.00, 6.986E20, 0.750],
    "O2": [0.00, 4.863E20, 0.750],
    "Ar": [0.00, 4.487E20, 0.870],
    "He": [-0.40, 1.700E21, 0.691],
    "H": [-0.25, 3.305E21, 0.500],
}
# Values of six sets of species dependant coefficients
# applicable to the empirical expression representing the flux
# term in the equation for number density of the four species
# listed
table_7 = {
    # [Qi, qi, Ui, ui, Wi, wi] for O, O2, Ar and He
    # units : [m{-3}, m{-3}, m, m, m{-3}, m{-3}]
    # qi is not zero for O for 86km <= Z <= 97km
    "O": [-5.809644e-13, -3.416248e-12, 56903.11,
           97000.0, 2.706240e-14, 5.008765e-13],
    "O2": [1.366212e-13, 0, 86000.0,
           None, 8.333333e-14, None],
    "Ar": [9.434079e-14, 0, 86000.0,
           None, 8.333333e-14, None],
    "He": [-2.457369e-13, 0, 86000.0,
           None, 6.666667e-13, None]
}
# Number densities of various species at 86 km altitude
table_9 = {
#   "specie": number density in m**{-3}
    "N2": 1.129794e20,
    "O": 8.6e16,
    "O2": 3.030898e19,
    "Ar": 1.351400e18,
    "He": 7.5817e14
}
discontinuity_point_1 = 100000
discontinuity_point_2 = 97000
# Optimal grid of the N2 number density: 901 heights, mesh of 20001 points.
# Columns: height (m), number density (m^-3). Read only: it is a constant.
optimal_grid_N2 = np.load(
    Path(__file__).parent / "data" / "optimal_grid_N2_901_20001.npy"
)
optimal_grid_O2 = np.load(
    Path(__file__).parent / "data" / "optimal_grid_O2_901_20001.npy"
)
optimal_grid_O = np.load(
    Path(__file__).parent / "data" / "optimal_grid_O_901_20001.npy"
)
optimal_grid_Ar = np.load(
    Path(__file__).parent / "data" / "optimal_grid_Ar_901_20001.npy"
)
optimal_grid_He = np.load(
    Path(__file__).parent / "data" / "optimal_grid_He_901_20001.npy"
)
optimal_grid_H = np.load(
    Path(__file__).parent / "data" / "optimal_grid_H_901_20001.npy"
)
optimal_grid_N2.flags.writeable = False
optimal_grid_O2.flags.writeable = False
optimal_grid_O.flags.writeable = False
optimal_grid_Ar.flags.writeable = False
optimal_grid_He.flags.writeable = False
optimal_grid_H.flags.writeable = False

grid_species = {
    "N2": optimal_grid_N2,
    "O2": optimal_grid_O2,
    "O" : optimal_grid_O,
    "Ar": optimal_grid_Ar,
    "He": optimal_grid_He,
    "H" : optimal_grid_H
}

diffusing_through_N2 = ["O", "O2"]
diffusing_through_N2_O_O2 = ["Ar", "He"]
diffusing_through_N2_O_O2_Ar_He = ["H"]

M_H = 1.00794 # Molar mass of atomic hydrogen, source from Wikipedia
lower_bound_H = 150000 # meters, where number density of H begin computation

optimal_pressure_grid = np.load(
    Path(__file__).parent / "data" / "optimal_pressure_grid_901_20001.npy"
)
optimal_pressure_grid.flags.writeable = False
optimal_log_pressure_grid = np.load(
    Path(__file__).parent / "data" / "optimal_log_pressure_grid_901_20001.npy"
)
optimal_log_pressure_grid.flags.writeable = False