# Framing

This page outlines the assumptions used for this project, as well as the type of vehicle being simulated and its characteristics, such as its mass, geometry, etc.

## Data of reference

For the spacecraft to be simulated, we will use the Falcon 9 as a basis; its first stage is reusable and will be the subject of an in-depth study during the project.
The table below summarizes the data currently available to the public on the internet.

Numbers in square brackets refer to the entries of the [References](#references) section; the page numbers are the printed page numbers of the document. Values marked (*) were converted or computed from the figures of the cited document; they are not printed in it. Empty cells are values that are not provided by [1] and that remain to be determined.

### Structure

| Characteristic | First stage | Second stage | Ref. |
|---|---|---|---|
| Total height (both stages, interstage, standard fairing) | 70 m (229.6 ft) | | [1, Tab. 2-1, p. 9] |
| Total height (with extended fairing) | 75.2 m (246.7 ft) | | [1, Tab. 2-1, p. 9] |
| Height of the stage alone | | | |
| Diameter | 3.66 m (12 ft) | 3.66 m (12 ft) | [1, Tab. 2-1, p. 9] |
| Fairing diameter | 5.2 m (17 ft) | | [1, Fig. 1-2, p. 3; §1.1, p. 1] |
| Tank structure | LOX tank: monocoque; fuel tank: skin and stringer | LOX tank: monocoque; fuel tank: skin and stringer | [1, Tab. 2-1, p. 9] |
| Material | Aluminum-lithium skin; aluminum domes | Aluminum-lithium skin; aluminum domes | [1, Tab. 2-1, p. 9; §2.3, p. 8] |
| Tank layout | Common dome between LOX and RP-1 tanks; double-wall LOX transfer tube through the center of the RP-1 tank | Shorter version of the first stage tank | [1, §2.3, pp. 8-9] |
| Interstage | Composite (aluminum honeycomb core, carbon fiber face sheets), fixed to the forward end of the first stage tank | | [1, §2.3, pp. 8-9] |
| Landing legs | 4 deployable legs at the base | | [1, §2.3, p. 8] |
| Landing legs: span, length, mass | | | |
| Grid fins | 4, near the top of the first stage | | [1, §2.3, p. 8] |
| Grid fins: dimensions (span, chord), mass | | | |
| Dry (empty) mass | | | |
| Propellant mass (LOX, RP-1) | | | |
| Gross mass at liftoff | | | |
| Center of gravity position (full and empty) | | | |
| Moments of inertia (Ixx, Iyy, Izz) and products of inertia | | | |
| Reference length and reference area | | | |
| Aerodynamic coefficients (drag, lift, pitching moment vs Mach number and angle of attack) | | | |

### Propulsion

| Characteristic | First stage | Second stage | Ref. |
|---|---|---|---|
| Engine designation | Merlin 1D (M1D) | Merlin Vacuum (MVac) | [1, Tab. 2-1, p. 9] |
| Number of engines | 9 (1 center + 8 in a circular pattern) | 1 | [1, Tab. 2-1, p. 9; §2.3, p. 8] |
| Engine cycle | Liquid, gas generator | Liquid, gas generator | [1, Tab. 2-1, p. 9] |
| Propellant | LOX / RP-1 (kerosene) | LOX / RP-1 (kerosene) | [1, Tab. 2-1, p. 9] |
| Feed system | Turbopump | Turbopump | [1, Tab. 2-1, p. 9] |
| Thrust per engine | 845 kN (190,000 lbf) at sea level | 981 kN (220,500 lbf) in vacuum | [1, §2.3, p. 8; Tab. 2-1, p. 9] |
| Thrust per engine in vacuum (first stage) / at sea level (second stage) | | | |
| Total thrust at liftoff | 7,605 kN (1,710,000 lbf) at sea level (see note 1) | 981 kN (220,500 lbf) in vacuum | [1, §2.3, p. 8; Tab. 2-1, p. 9] |
| Throttle range (per engine, as stated for the stage) | 190,000 lbf to 108,300 lbf at sea level, i.e. 845 kN to about 482 kN (*), about 57 % of max thrust (*) | 220,500 lbf to 140,679 lbf, i.e. 981 kN to about 626 kN (*), about 64 % of max thrust (*) | [1, Tab. 2-1, p. 9] |
| Specific impulse (sea level / vacuum) | | | |
| Mass flow rate per engine | | | |
| Burn time | | | |
| Engine mass | | | |
| Restart capability | Yes | Yes (dual redundant TEA-TEB igniters) | [1, Tab. 2-1, p. 9; §2.3, p. 9] |
| Nozzle | | Fixed, non-deploying, expansion ratio 165:1 | [1, §1.5.1, p. 5; §2.3, p. 9] |
| Tank pressurization | Heated helium | Heated helium | [1, Tab. 2-1, p. 9] |
| Thrust vector control | Gimbaled engines, using the high-pressure RP-1 as hydraulic fluid | Gimbaled engine | [1, §1.5.1, p. 4; Tab. 2-1, p. 9] |
| Gimbal range and rate | | | |

### Attitude control

| Axis / phase | First stage | Second stage | Ref. |
|---|---|---|---|
| Pitch, yaw (ascent) | Gimbaled engines | Gimbaled engine / nitrogen gas thrusters | [1, Tab. 2-1, p. 9] |
| Roll (ascent) | Gimbaled engines | Nitrogen gas thrusters | [1, Tab. 2-1, p. 9] |
| Coast attitude control | Nitrogen gas thrusters (recovery only) | Nitrogen gas thrusters | [1, Tab. 2-1, p. 9] |
| Cold gas thrusters: number, position, thrust, specific impulse | | | |
| Aerodynamic control during descent | 4 grid fins (steer lift produced by the stage) | | [1, Fig. 10-11, p. 84] |
| Grid fins: deflection range and rate | | | |

### Operations and sample flight events

| Characteristic | Value | Ref. |
|---|---|---|
| Shutdown process | Commanded shutdown (both stages) | [1, Tab. 2-1, p. 9] |
| Stage separation system | Pneumatically actuated separation mechanism: mechanical latches at 3 points, 4 pneumatic pushers (including a redundant center pusher) | [1, Tab. 2-1, p. 9; §2.4, p. 9] |
| Max Q | T+74 s (GTO mission), T+67 s (LEO mission) | [1, Tab. 10-3 and 10-4, p. 85] |
| Main engine cutoff (MECO) | T+147 s (GTO), T+145 s (LEO) | [1, Tab. 10-3 and 10-4, p. 85] |
| Stage separation | T+151 s (GTO), T+148 s (LEO) | [1, Tab. 10-3 and 10-4, p. 85] |
| Second engine start 1 (SES-1) | T+158 s (GTO), T+156 s (LEO) | [1, Tab. 10-3 and 10-4, p. 85] |
| Fairing separation | T+222 s (GTO), T+195 s (LEO) | [1, Tab. 10-3 and 10-4, p. 85] |
| Recovery sequence (qualitative only, no times or values given) | Flip maneuver (cold gas thrusters), grid fins deploy, entry burn, aerodynamic guidance, vertical landing burn, autonomous droneship landing. Falcon Heavy side boosters also perform a boostback burn | [1, Fig. 10-11 and 10-12, p. 84; Tab. 2-1, p. 9] |
| Altitude and velocity at stage separation | | |
| Boostback burn (start time, duration) | | |
| Entry burn (start time, duration, altitude) | | |
| Landing burn (start time, duration, altitude) | | |
| Touchdown velocity | | |

### Notes

1. **Inconsistency in the guide:** Table 2-1 (p. 9) of [1] gives a first stage total thrust of "7,686 kN (sea level) (1,710,000 lbf)". The text (§2.3, p. 8) gives 9 × 845 kN = 7,605 kN (1,710,000 lbf). 1,710,000 lbf equals about 7,606 kN, so the 7,686 kN value in the table appears to be a typo. The 7,605 kN value is used here.

### References

[1] SpaceX, "Falcon User's Guide," Space Exploration Technologies Corp., Hawthorne, CA, USA, Ver. 8, Mar. 2025.

## Hypothesis
