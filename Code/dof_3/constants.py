#!/usr/bin/env python3
"""Constants used for the 3-DOF simulation.

Author: Adrien Delmas
Date: 15/12/2026
Description: The constants here are for the different models and 
             therefore, one constant can have different values for
             different models.
"""

#=======================
#         US76
#=======================

# Category I
boltzman_k = 1.380622E-23 # Nm/K
M_N2  = 28.0134  # kg/kmol
M_O2  = 31.9988  # kg/kmol
M_Ar  = 39.948   # kg/kmol
M_CO2 = 44.00995 # kg/kmol
M_Ne  = 20.183   # kg/kmol
M_He  = 4.0026   # kg/kmol
M_Kr  = 83.80    # kg/kmol
M_Xe  = 131.30   # kg/kmol
M_CH4 = 16.04303 # kg/kmol
M_H2  = 20.1594  # kg/kmol
avogadro_Na = 6.022169e26 # kmol^-1
gas_R = 8.31432e3 # Nm/(kmol*K)

# Category II
F_N2  = 0.78084     # dimensionless
F_O2  = 0.209476    # dimensionless
F_Ar  = 0.00934     # dimensionless
F_CO2 = 0.000314    # dimensionless
F_Ne  = 0.00001818  # dimensionless
F_He  = 0.00000524  # dimensionless
F_Kr  = 0.00000114  # dimensionless
F_Xe  = 0.000000087 # dimensionless
F_CH4 = 0.000002    # dimensionless
F_H2  = 0.0000005   # dimensionless
g_o = 9.80665 # m/s²
g_o_prime = 9.80665 # m²/(s²*m)
geopotential_heights = {
    0: -6.5,      # H0 (km), LM0 (K/km)
    11: 0.0,      # H1 (km), LM1 (K/km)
    20: 1.0,      # H2 (km), LM2 (K/km)
    32: 2.8,      # H3 (km), LM3 (K/km)
    47: 0.0,      # H4 (km), LM4 (K/km)
    51: -2.8,     # H5 (km), LM5 (K/km)
    71: -2.0,     # H6 (km), LM6 (K/km)
    84.8520: None # H7 (km)
}
Po = 1.013250e5 # N/m²
ro = 6356.766 # km
To = 288.15 # K
S = 110 # K, Sutherland constant
beta = 1.458e6 # kg/(s*m*K^0.5), dynamic viscosity constant
gamma = 1.400 # dimensionless, ratio of specific heat of air
sigma = 3.65E-10 # m, mean effective collision diameter of molecules
