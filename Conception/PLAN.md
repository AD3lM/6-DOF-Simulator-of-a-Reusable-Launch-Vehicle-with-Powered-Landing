# Plan

## Scope of the document

This plan is divided into several sections and documents the various milestones achieved throughout the project. It serves both as a way for me to plan the project's implementation and to keep track of what has been done and in what order.

## Milestones

### Part 0 : Framing

Frame the context I am building this project.

- [x] Rocket used for the simulation.
- [x] Public dataset of mass, thrust, geometry etc.
- [x] List of hypothesis of the simulation.
- [x] Norms of referential, unit (SI) and quaternions.
- [x] Setting Git public repository.
- [x] Workflow Git Action for automated test.
- [x] Add a linter and a coverage.

### Part 1 : Mathematical tools

All the mathematical tools used throughout the project. They are explicitly implemented in this project for educational purposes. The validity of this implementation can be verified using a mathematical library with a proven track record of reliability. Basic operations, such as those involving matrices, are handled by the NumPy library.

- [x] Quaternion multiplication, conjugated and conversions functions.
- [x] Differential Equation Solver - RK4 - and Order of Convergence.
- [ ] Adapting Quaternion to the RK4 implemented.
- [ ] Adding potential operations that would hae been missed.

### Part 2 : 6-DOF dynamic core

This is only a simulation of how the vehicle will react given forces that will be implemented in the next parts. I will do a 3-DOF for simplification before adding difficulty and doing a 6-DOF. To check if it is correctly implemented, it will undergo very basic and simplified forces such as constant gravitation and initial velocity, within a basic environnment such as a Flat Earth model. 

- [x] 3-DOF : Follow the zipfel documentation from p271 to p272
- [ ] 3-DOF : Implement the initialisation matrix function
- [x] Implementing a 3-DOF simulation.
- [ ] Implementing a 6-DOF simulation.

### Part 3 : Environnment

This will modelize the atmosphere, the gravitation as well as the wind.
As for the previous part, one implementation will be dedicated to the 3-DOF simulation and one for the 6-DOF simulation.

- [ ] 3-DOF : Implement the US Standard Atmosphere 1976 modelisation (0 to 86km)
- [ ] 3-DOF : Implement exponential model from US76 (above 86km) - simplification
- [ ] 3-DOF : Implement WGS-84 gravity model - fixed earth hypothesis
- [ ] 3-DOF : Implement HWM14 model for climatology and Dryden / MIL-HDBK-1797 for turbulences
