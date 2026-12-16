# Framing

This page outlines the assumptions used for this project, as well as the type of vehicle being simulated and its characteristics, such as its mass, geometry, etc.

## Data of reference

For the spacecraft to be simulated, we will use the Falcon 9 as a basis; its first stage is reusable and will be the subject of an in-depth study during the project.
The table below summarizes the data currently available to the public on the internet.

Numbers in square brackets refer to the entries of the [References](#references) section; the page numbers are the printed page numbers of the document. Values marked (*) were converted or computed from the figures of the cited document; they are not printed in it.

### Structure

| Characteristic | First stage | Second stage | Ref. |
|---|---|---|---|
| Total height (both stages, interstage, standard fairing) | 74.5 m (244.4 ft) (*) | | [2, Specifications table and fairing description] (*), see note 2 |
| Total height (with extended fairing) | 79.7 m (261.5 ft) (*) | | [1, Tab. 2-1, p. 9] and [2] (*), see note 2 |
| Height of the stage alone | 41.2 m (135.2 ft); 47.7 m (156.5 ft) with interstage | 13.8 m (45.3 ft) | [2, Specifications table] |
| Diameter | 3.66 m (12 ft) | 3.66 m (12 ft) | [1, Tab. 2-1, p. 9] |
| Fairing diameter | 5.2 m (17 ft) | | [1, Fig. 1-2, p. 3; §1.1, p. 1] |
| Tank structure | LOX tank: monocoque; fuel tank: skin and stringer | LOX tank: monocoque; fuel tank: skin and stringer | [1, Tab. 2-1, p. 9] |
| Material | Aluminum-lithium skin; aluminum domes | Aluminum-lithium skin; aluminum domes | [1, Tab. 2-1, p. 9; §2.3, p. 8] |
| Tank layout | Common dome between LOX and RP-1 tanks; double-wall LOX transfer tube through the center of the RP-1 tank | Shorter version of the first stage tank | [1, §2.3, pp. 8-9] |
| Interstage | Composite (aluminum honeycomb core, carbon fiber face sheets), fixed to the forward end of the first stage tank | | [1, §2.3, pp. 8-9] |
| Landing legs | 4 deployable legs at the base | | [1, §2.3, p. 8] |
| Landing legs: span, length, mass | Span: about 19 m (*), i.e. about 9.5 m from the stage axis to each foot contact point (my estimate from a photograph, ± 1.5 m); length of the main strut: about 11.5 m (my estimate, ± 2 m); mass: about 2,000 kg for the 4 legs (4 × 500 kg), value used in [5] | | [3], see note 6; [5, Tab. 2], see note 9 |
| Landing legs: material | Carbon fiber and aluminum honeycomb | | [2, Specifications table] |
| Grid fins | 4, near the top of the first stage | | [1, §2.3, p. 8] |
| Grid fins: dimensions (span, chord), mass | Overall dimensions of one fin: 157.5 × 123.2 × 39.4 cm (1.575 × 1.232 × 0.394 m), measured on an aluminum fin flown in 2017 (not a Block 5 fin); mass of one fin: up to about 235 kg (*) (my estimate, upper bound) | | [4], see note 7 |
| Grid fins: material | Aluminum, cork, RTV silicone (fin flown in 2017) | | [4], see note 7 |
| Fairing: length, mass | | 13 m, about 1,900 kg | [2, Fairing description] |
| Dry (empty) mass | 25,600 kg (56,423 lb) | 3,900 kg (8,598 lb) | [2, Specifications table] |
| Propellant mass (LOX, RP-1) | 395,700 kg (872,369 lb), LOX + RP-1 total | 92,670 kg (204,302 lb), LOX + RP-1 total | [2, Specifications table] |
| Gross mass at liftoff | 421,300 kg (*) | 96,570 kg (*) | [2, Specifications table] |
| Gross mass of the whole vehicle at liftoff | 549,000 kg (1,210,000 lb) | | [2, Infobox and performance table] |
| Center of gravity position (full and empty) | Whole rocket, measured along the axis from the exit plane of the central nozzle. Full (liftoff, 532,660 kg with fairing and a 17 t payload): about 29.4 m (*), i.e. 42 % of the total height of 70 m used in [5]. Empty (no propellant in either stage, fairing and payload still attached, 48,300 kg): about 37.9 m (*); without fairing and payload (29,600 kg): about 22.4 m (*). First stage alone after separation: full (421,300 kg) about 22.5 m (*), empty about 18 m (*), and 15.26 m at the start of the aerodynamic glide | | [5, Tab. 2 and 4] (*), see note 10 |
| Moments of inertia (Ixx, Iyy, Izz) and products of inertia | About the center of gravity, whole rocket. Full: Iyy = Izz ≈ 1.45 × 10⁸ kg·m², Ixx ≈ 1.0 × 10⁶ kg·m². Empty (as above, fairing and payload attached): Iyy = Izz ≈ 2.8 × 10⁷ kg·m², Ixx ≈ 2.1 × 10⁵ kg·m². First stage alone: full Iyy = Izz ≈ 5.1 × 10⁷ kg·m², Ixx ≈ 7.7 × 10⁵ kg·m²; empty Iyy = Izz ≈ 5.0 × 10⁶ kg·m², Ixx ≈ 1.3 × 10⁵ kg·m². Products of inertia: I assumed zero (axisymmetric rocket) | | [5, Tab. 2] (*), see note 10 |
| Reference length and reference area | Reference length: 3.66 m (diameter). Reference area: 10.52 m² (π d² / 4) | | [5, §2.1], see note 11 |
| Aerodynamic coefficients (drag, lift, pitching moment vs Mach number and angle of attack) | One flight condition only (start of the aerodynamic glide, V = 1,689.7 m/s, about Mach 5.4 (*), plume off, tail first, no fin deflection): CD = 1.645, CL = 0, Cm = 0 at 180° angle of attack; CD = 1.686, CL = −0.126, Cm = −0.464 at 185°; CD = 1.810, CL = −0.589, Cm = −2.271 at 190°. I did not find a table versus Mach number | | [5, Tab. 4 and 5], see note 11 |

### Propulsion

| Characteristic | First stage | Second stage | Ref. |
|---|---|---|---|
| Engine designation | Merlin 1D (M1D) | Merlin Vacuum (MVac) | [1, Tab. 2-1, p. 9] |
| Number of engines | 9 (1 center + 8 in a circular pattern) | 1 | [1, Tab. 2-1, p. 9; §2.3, p. 8] |
| Engine cycle | Liquid, gas generator | Liquid, gas generator | [1, Tab. 2-1, p. 9] |
| Propellant | LOX / RP-1 (kerosene) | LOX / RP-1 (kerosene) | [1, Tab. 2-1, p. 9] |
| Feed system | Turbopump | Turbopump | [1, Tab. 2-1, p. 9] |
| Thrust per engine | 845 kN (190,000 lbf) at sea level | 981 kN (220,500 lbf) in vacuum | [1, §2.3, p. 8; Tab. 2-1, p. 9] |
| Thrust per engine in vacuum (first stage) / at sea level (second stage) | 931.6 kN (209,400 lbf) (*), i.e. 8,384 kN (*) for the stage in vacuum | Not applicable (vacuum engine, cannot operate at sea level) | [1, §2.3, p. 8] and [2, Specifications table] (*), see note 3 |
| Total thrust at liftoff | 7,605 kN (1,710,000 lbf) at sea level (see note 1) | 981 kN (220,500 lbf) in vacuum | [1, §2.3, p. 8; Tab. 2-1, p. 9] |
| Throttle range (per engine, as stated for the stage) | 190,000 lbf to 108,300 lbf at sea level, i.e. 845 kN to about 482 kN (*), about 57 % of max thrust (*) | 220,500 lbf to 140,679 lbf, i.e. 981 kN to about 626 kN (*), about 64 % of max thrust (*) | [1, Tab. 2-1, p. 9] |
| Specific impulse (sea level / vacuum) | 283 s / 312 s | 348 s (vacuum) | [2, Specifications table] |
| Mass flow rate per engine | 304.5 kg/s (*) | 287.5 kg/s (*) | [1, §2.3, p. 8; Tab. 2-1, p. 9] and [2, Specifications table] (*), see note 3 |
| Burn time | about 144 s (*) | about 322 s (*) | [2, Specifications table] (*), see notes 4 and 5 |
| Engine mass | 470 kg per engine (4,230 kg for the 9 engines) | About 700 kg (estimate of [5], includes the long nozzle extension) | [6]; [5, Tab. 2], see note 12 |
| Restart capability | Yes | Yes (dual redundant TEA-TEB igniters) | [1, Tab. 2-1, p. 9; §2.3, p. 9] |
| Nozzle | Gimbaled bell nozzle, expansion ratio 16:1, throat area 0.042 m²; exit area about 0.67 m² and exit diameter about 0.92 m (*) | Fixed, non-deploying, expansion ratio 165:1 | [1, §1.5.1, p. 5; §2.3, p. 9] (second stage); [5, §2.2] and [6] (first stage), see note 12 |
| Tank pressurization | Heated helium | Heated helium | [1, Tab. 2-1, p. 9] |
| Thrust vector control | Gimbaled engines, using the high-pressure RP-1 as hydraulic fluid | Gimbaled engine | [1, §1.5.1, p. 4; Tab. 2-1, p. 9] |
| Gimbal range and rate | I did not find them. I assumed a range of ± 5°. Rate: not found | I did not find them. I assumed a range of ± 5°. Rate: not found | My assumption, see note 14 |

### Attitude control

| Axis / phase | First stage | Second stage | Ref. |
|---|---|---|---|
| Pitch, yaw (ascent) | Gimbaled engines | Gimbaled engine / nitrogen gas thrusters | [1, Tab. 2-1, p. 9] |
| Roll (ascent) | Gimbaled engines | Nitrogen gas thrusters | [1, Tab. 2-1, p. 9] |
| Coast attitude control | Nitrogen gas thrusters (recovery only) | Nitrogen gas thrusters | [1, Tab. 2-1, p. 9] |
| Cold gas thrusters: number, position, thrust, specific impulse | Nitrogen. I did not find the number, position and thrust. I assumed a specific impulse of about 70 s (typical value for a nitrogen cold gas thruster) | Nitrogen. I did not find the number, position, thrust and specific impulse | My assumption, see note 14 |
| Aerodynamic control during descent | 4 grid fins (steer lift produced by the stage) | | [1, Fig. 10-11, p. 84] |
| Grid fins: deflection range and rate | I did not find them. I assumed a range of ± 30°. Rate: not found. The only related data point is a 10° deflection of the planar fins of the model of [5] in a trim analysis | | [5, §5.3], my assumption, see note 14 |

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
| Altitude and velocity at stage separation | Altitude about 70 km; velocity about 2,250 m/s at MECO (T+150 s), read on a plot (± 100 m/s) (*). Downrange landing of a LEO mission | [5, §3 and Fig. 7], see note 13 |
| Boostback burn (start time, duration) | Start: T+2:42 (162 s) for a return to launch site (CRS-9), with 3 of the 9 engines. Duration: I did not find it. No boostback for the downrange landing of [5] | [7]; [8], see note 13 |
| Entry burn (start time, duration, altitude) | Start: T+403 s (downrange landing, [5]) or T+6:31 = 391 s (return to launch site, [7]). Duration: 18 s (T+403 to T+421 s). Altitude: about 70 km to 40 km | [5, Tab. 3]; [7]; [8], see note 13 |
| Landing burn (start time, duration, altitude) | Start: T+498 s (downrange landing, [5]) or T+7:38 = 458 s (return to launch site, [7]). Duration: 23 s (T+498 to T+521 s). Start altitude: about 3 km (*). About 4 % of the propellant remains at touchdown | [5, Tab. 3, Fig. 7 and 10]; [7], see note 13 |
| Touchdown velocity | Not stated as a number. Design target: zero vertical velocity at touchdown; the trajectory of [5] ends the landing burn at about 0 m/s. I assumed about 1 to 2 m/s for the simulation | [8]; [5, Fig. 7], my assumption, see note 13 |

### Notes

1. **Inconsistency in the guide:** Table 2-1 (p. 9) of [1] gives a first stage total thrust of "7,686 kN (sea level) (1,710,000 lbf)". The text (§2.3, p. 8) gives 9 × 845 kN = 7,605 kN (1,710,000 lbf). 1,710,000 lbf equals about 7,606 kN, so the 7,686 kN value in the table appears to be a typo. I use the 7,605 kN value, so the thrust per engine is 845 kN. The Wikipedia article [2] mentions 854 kN per engine, which gives 9 × 854 = 7,686 kN, the same figure as the guide's table; this is most likely the same digit transposition (845 → 854), so I do not use 854 kN.
2. **Total height:** [1] gives 70 m (standard fairing) and 75.2 m (extended fairing), whereas the stage heights of [2] do not add up to this value: first stage with interstage 47.7 m + second stage 13.8 m + fairing 13 m = 74.5 m. To keep the model consistent, I take the total height as the sum of the heights of the elements stacked end to end (74.5 m), not the figure of the guide. The extended fairing is 5.2 m longer than the standard one in [1] (75.2 − 70 m), so I apply the same increment: 74.5 + 5.2 = 79.7 m. This assumes that the heights of [2] do not overlap and that the 47.7 m includes the interstage.
3. **Thrust, specific impulse and mass flow (first stage):** [2] gives 283 s (sea level) and 312 s (vacuum) with 7,607 kN and 8,227 kN, which yields a mass flow of 304.6 kg/s at sea level but 298.7 kg/s in vacuum, whereas it must be the same. With [1] as reference, I keep the sea-level thrust of 845 kN per engine and the Isp values of [2], so the mass flow is 845 kN / (283 s × 9.80665 m/s²) = 304.5 kg/s, and the vacuum thrust per engine is 304.5 kg/s × 312 s × 9.80665 m/s² = 931.6 kN (8,384 kN for 9 engines). I therefore do not use the 8,227 kN (914 kN per engine) of [2]. The mass flow of the second stage is 981 kN / (348 s × 9.80665 m/s²) = 287.5 kg/s, with the thrust of [1].
4. **Burn time of the first stage:** [2] gives 162 s, which is not compatible with the other data: at full thrust, the 9 engines (9 × 304.5 = 2,740 kg/s) consume the 395,700 kg of propellant in 395,700 / 2,740 = 144 s, which matches the MECO of [1] (T+145 s for LEO, T+147 s for GTO). I therefore abandon the 162 s and replace it by 144 s. This value assumes a constant full thrust and that the whole propellant mass is burned (no landing reserve, no throttling).
5. **Burn time of the second stage:** [2] gives 397 s, which is not compatible with the propellant mass, the thrust and the Isp: 92,670 kg / 287.5 kg/s = 322 s. I consider the 397 s wrong and replace it by 322 s, computed from the propellant mass and the mass flow, which themselves derive from the thrust of [1] and the Isp of [2]. Same assumptions as note 4.
6. **Landing legs span (estimate):** no source gives the span of the legs. I estimated it from a photograph of a Falcon 9 first stage standing on its deployed legs (file `Documentation/1stageF9LegsEstimation.PNG`, see [3]). My scale is the diameter of the stage at its base, 3.66 m from [1], which I measured on the photograph (about 60 px), because the feet are at the same distance from the camera as the base of the stage. The horizontal distance between the two feet is about 310 px, i.e. about 5.2 diameters, hence a span of about 19 m and about 9.5 m from the stage axis to each foot contact point (± 1.5 m). My first estimate used the height of the stage alone (41.2 m from [2]) as scale and gave 11.77 m from the axis (span 23.5 m); I abandoned it because the photograph is taken from below, so the top of the stage is farther from the camera than its base and appears smaller: the average scale over the height is smaller than the scale at the feet, which overestimates the distance (it also depends on whether the 41.2 m includes the interstage). The result is consistent with the span of about 18 m reported in the Wikipedia article on the first-stage landing tests, itself citing NASASpaceflight.com (2014), which I could not read directly and therefore do not use as a source. Limits: this is a measurement on a single photograph, the perspective is only corrected through the local scale (the legs are not exactly in the plane of the image), and a reading error of ± 5 px on the stage width gives about ± 8 %.

   **Landing legs length (estimate):** the legs are made of two parts that start from the stage at different heights and meet at the same foot contact point, so the length I give is the one of the main strut, which carries the landing load, as a straight line between its attachment on the stage and the foot. I use the same photograph and the same scale (3.66 m for about 60 px, i.e. about 16.4 px/m). The attachment is at the radius of the stage (1.83 m from the axis) and about 145 px above the ground, i.e. about 8.8 m. The foot is at about 9.5 m from the axis, so the horizontal offset is 9.5 − 1.83 ≈ 7.7 m and the length is √(7.7² + 8.8²) ≈ 11.7 m, rounded to about 11.5 m (± 2 m). The leg is then about 40° from the vertical. Limits: the attachment height is read to about ± 1 m, the image is small (515 px wide), so the lower brace and its attachment are not readable and I do not give its length, and I do not know the booster version of the photograph. For the mass of the legs, see note 9.
7. **Grid fins dimensions:** they come from the collection record of the National Air and Space Museum (Smithsonian Institution) [4], which describes a real grid fin donated by SpaceX in 2022. This fin flew on the Falcon 9 that launched Koreasat-5A on October 30, 2017, and is made of aluminum ("Aluminum, Cork, RTV silicone"). The record gives the overall size as 157.5 × 123.2 × 39.4 cm (L × W × H), without saying which dimension is the span and which is the chord; I think the smallest one (39.4 cm) is most likely the depth of the lattice in the flow direction (the chord) and the other two the plane of the lattice, but this is my interpretation. The material row is the one of this fin, "Aluminum, Cork, RTV silicone", from [4]. Limits: the record does not give the Block or the booster, and the fin is an aluminum fin of 2017, whereas [2] reports that later fins are larger and made of titanium, so these dimensions and this material may not apply to the Block 5. The mass of the bare fin is not recorded: the record gives 254.5 kg for the fin on its original pallet (295.7 kg with the display stand and fork attachments). I therefore estimate the mass of one fin as an upper bound: 254.5 kg minus an assumed pallet of at least 20 kg (the pallet mass is not given), i.e. up to about 235 kg (*). With a pallet of 50 kg the value would be about 205 kg. I also considered a lower estimate based on the lattice of the fin (about 80 to 170 kg for walls of 2 to 4 mm and a cell pitch of 10 cm), but its parameters are my assumptions, not sourced, so I do not use it. The cork, the silicone, the hinge shaft and the frame may explain part of the difference between the two estimates.
8. **Main source of the rows added afterwards:** [5] is a paper from the German Aerospace Center (DLR) that defines a generic reusable-launcher model ("RFZ") for CFD studies. Its geometry is "based on the SpaceX Falcon 9" and "generated using drawings and images of the Falcon 9 freely available on the internet", its masses are the author's estimates ("estimate aided by" Wikipedia), and its fins are planar, not grid fins. Its values are therefore not SpaceX data: they are the best published figures I found, not measurements. Its trajectory comes from "publicised Falcon 9 launches and video analysis", for a downrange landing of a LEO mission.
9. **Landing legs mass:** [5] uses 4 legs × 500 kg = 2,000 kg, which it attributes to a 2013 Quora answer by Elon Musk (its reference 10). I could not check it and it is a secondary quotation, probably for the v1.1 legs, not the Block 5 ones.
10. **Center of gravity and moments of inertia:** the positions are measured from the exit plane of the central nozzle, as in [5]. I use the components of Tab. 2 of [5]: first stage shell 8,000 kg at 21.0 m; fins 1,520 kg at 40.3 m; engines 4,230 kg at 0.452 m; legs 2,000 kg at 6.66 m; RP-1 tank 120,300 kg at 9.07 m; LOX tank 281,050 kg at 28.6 m; interstage 400 kg at 44.8 m; second stage shell 3,300 kg at 52.2 m; second stage engine 700 kg at 43.8 m; second stage RP-1 and LOX 27,600 kg at 49.4 m and 64,860 kg at 54.3 m; fairing and payload 18,700 kg (1.7 t of fairing and 17 t of payload) at 62.5 m. For the whole rocket at liftoff, the total is 532,660 kg and the mass-weighted center of gravity is 29.4 m (29.3 m in [5]). For the empty rocket, I remove all the propellant but keep the fairing and the payload; the dry masses of [5] add up to only 16,150 kg for the first stage, whereas the mass I use is 25,600 kg, so I place the missing 9,450 kg like the shell (21.0 m); this gives 48,300 kg and 37.9 m (29,600 kg and 22.4 m without fairing and payload). For the first stage alone (417,500 kg full), the center of gravity is 22.5 m full and about 18 m empty (16.2 m with the dry masses of [5]); the 15.26 m is the center of gravity used by [5] at the start of the aerodynamic glide (Tab. 4). I computed the moments of inertia myself from the same components: propellant as solid cylinders of radius 1.83 m (lengths 13.9 m for the first stage RP-1, 23.1 m for its LOX, 3.2 m and 5.4 m for the second stage, from the propellant masses of this table, an O/F ratio of 2.35 from [5] and densities of 810 and 1,141 kg/m³), shells as thin cylinders (39 m and 13.8 m), the fairing and payload as a cylinder of radius 2.6 m and length 13 m, other components as point masses, and the roll inertia with assumed radii (engines 1.1 m, fins 2.5 m, deployed legs 5.5 m). The densities and radii are my assumptions. Limits: order of magnitude only (probably ± 20 % for Iyy, more for Ixx), the legs are counted as deployed for the roll inertia whatever the flight phase, and I assume the products of inertia to be zero by axisymmetry.
11. **Reference length, reference area and aerodynamic coefficients:** aerodynamic coefficients have no unit: the drag force is D = ½ ρ V² S CD, and a moment is M = ½ ρ V² S L Cm, where ρ is the air density and V the speed. S is the reference area and L the reference length: they are only a convention that must be the same when computing a coefficient and when using it. Here [5] takes the diameter of the rocket as the reference length (3.66 m) and the cross-section area of the rocket as the reference area, π × 3.66² / 4 = 10.52 m². If another convention is used in the simulation, the coefficients must be converted. [5] gives a single CFD test point at the start of the aerodynamic glide: 1,689.7 m/s, 368.1 Pa, 245.4 K, i.e. about Mach 5.4 (speed of sound of 314 m/s that I computed with γ = 1.4), plume off, with the vehicle flying tail first (angle of attack of 180° means symmetric flow). The coefficients are those of the planar-fin RFZ model, not the Falcon 9 grid fins, so they do not describe the real stage. The moments are taken about 15.26 m from the nozzle exit plane. With a 10° fin deflection, the same source gives CD = 1.660 / 1.681 / 1.785, CL = 0.081 / −0.025 / −0.458 and Cm = 0.617 / 0.209 / −1.439 at 180° / 185° / 190°. I did not find a drag, lift or moment table versus Mach number and angle of attack for the Falcon 9; I may compute precise values with my own simulations.
12. **Engine mass and nozzle:** the 470 kg of the Merlin 1D is the dry mass of the infobox of [6] (a model summary of another part of the article contradicted it, so it should be checked on the live page); [5] uses the same value for each of the 9 engines. For the Merlin Vacuum, I found no mass: the 700 kg is the estimate of [5] (including the long nozzle extension). The expansion ratio of 16:1 and the throat area of 0.042 m² are from [5]; [6] gives 16 as a design goal. I computed the exit area (16 × 0.042 = 0.672 m²) and the exit diameter; they agree with the 0.92 m engine diameter of [6].
13. **Flight events:** [5] gives for a downrange landing of a LEO mission: MECO at T+150 s (T+145 s in [1]), re-entry burn T+403 to T+421 s, landing burn T+498 to T+521 s. The altitude of about 70 km at stage separation is in its text; I read the velocity of about 2,250 m/s on its Fig. 7b, hence ± 100 m/s. I computed the start altitude of the landing burn (about 3 km) from the velocity of about 280 m/s that I read on the same figure at T+498 s, decreasing to about 0 in 23 s (distance ≈ ½ × 280 × 23 ≈ 3.2 km; ± 1 km). The times T+2:42, T+6:31 and T+7:38 are those of the mission timeline of [7] for a return to the launch site (CRS-9, July 2016); the duration of the boostback burn is not given there. The altitude range of 70 to 40 km for the entry burn is the description of a 2014 test in [8], and the three engines for the boostback burn are those of the early tests described in [8]. A zero vertical velocity at touchdown is the design target stated in [8] for the early tests; the 1 to 2 m/s I use is an assumption, because the stage cannot be exactly at zero speed when the legs touch the ground.
14. **Assumptions without source:** the gimbal range of ± 5°, the nitrogen cold gas thruster specific impulse of about 70 s and the grid fin deflection range of ± 30° are order-of-magnitude assumptions that I made; I found them in no source. I found no number for the gimbal rate, the cold gas thruster number, position and thrust, and the grid fin rate. They are parameters to be tuned or replaced. For the grid fins, the only related data point is the 10° deflection of the planar fins used by [5] to trim the vehicle at about 186° angle of attack.

## Hypothesis

### 6-DOF

For the simulation of the re-entry vehicle with 6 degrees of freedom, I need to define a few assumptions that will be used throughout the project.

- I am assuming that the Earth is ellipsoidal, rotating, and slightly flattened at the poles. More specifically, this corresponds to the WGS-84 Earth model used for the simulation. All information is listed in reference [9].
- I set the simulation in a geocentric coordinate system to account for the Earth's rotation.
- The entire project will use units from the International System of Units (SI).
- As for the quaternion convention, I will use the JPL convention, since that is the one used in the aerospace industry.
> Quaternions are written with the scalar part in the last position:
> $$\mathbf{q} = [q_i,\ q_j,\ q_k,\ q_w]^T = [\mathbf{q}_v^T,\ q_w]^T$$
>
> The project also uses the convention $ji = k$ (hence $ij = -k$), i.e. the JPL convention:
> $$i^2 = j^2 = k^2 = -ijk = -1 , \qquad ij = -k, \quad jk = -i, \quad ki = -j, \qquad ji = k, \quad kj = i, \quad ik = j$$

### 3-DOF

To understand, I first started to implement a 3-DOF simulation with its own hypothesis.

- It assume a flat earth model.
- The initial condition (position and velocity) are given.
- It use a NED referential.
- It takes the gravitation constant and equal to $g_0 = 9{,}80665\ \mathrm{m/s^2}$.
- The atmosphere model used is the US76.
- Temperature at 86km is discontinuous but the difference is negligable. 

## References

[1] SpaceX, "Falcon User's Guide," Space Exploration Technologies Corp., Hawthorne, CA, USA, Ver. 8, Mar. 2025.

[2] "Falcon 9," *Wikipedia, The Free Encyclopedia*. Accessed: Dec. 6, 2026. [Online]. Available: https://en.wikipedia.org/wiki/Falcon_9

[3] A. Delmas, "Estimation of the landing legs span and length of the Falcon 9 first stage from a photograph," unpublished, annotated image, `Documentation/1stageF9LegsEstimation.PNG`, 2026.

[4] National Air and Space Museum, Smithsonian Institution, "Grid Fin, Rocket, Launch Vehicle, Falcon 9," Inventory no. A20220607000, Washington, DC, USA. Accessed: Dec. 6, 2026. [Online]. Available: https://airandspace.si.edu/collection-objects/grid-fin-rocket-launch-vehicle-falcon-9/nasm_A20220607000

[5] T. Bykerk, "A standard model for the investigation of aerodynamic and aerothermal loads on a re-usable launch vehicle," in *Proc. Aerospace Europe Conf. 2023 (10th EUCASS – 9th CEAS)*, 2023, doi: 10.13009/EUCASS2023-018. [Online]. Available: https://www.eucass.eu/doi/EUCASS2023-018.pdf

[6] "SpaceX Merlin," *Wikipedia, The Free Encyclopedia*. Accessed: Dec. 6, 2026. [Online]. Available: https://en.wikipedia.org/wiki/SpaceX_Merlin

[7] SpaceX, "CRS-9 Dragon Resupply Mission," press kit, NASA, Jul. 2016. [Online]. Available: https://www.nasa.gov/sites/default/files/atoms/files/spacex_crs9_press_kit.pdf

[8] "Falcon 9 first-stage landing tests," *Wikipedia, The Free Encyclopedia*. Accessed: Dec. 6, 2026. [Online]. Available: https://en.wikipedia.org/wiki/Falcon_9_first-stage_landing_tests

[9] International Civil Aviation Organization, "World Geodetic System — 1984 (WGS-84) Manual," ICAO, Montréal, QC, Canada, Doc 9674 AN/946, 2nd ed., 2002. `Documentation/WGS-84.pdf`