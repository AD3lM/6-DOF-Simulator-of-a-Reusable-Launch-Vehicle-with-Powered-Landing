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
- [ ] Add a linter and a coverage.

### Part 1 : Mathematical tools

All the mathematical tools used throughout the project. They are explicitly implemented in this project for educational purposes. The validity of this implementation can be verified using a mathematical library with a proven track record of reliability. Basic operations, such as those involving matrices, are handled by the NumPy library.

- [ ] Quaternion multiplication, conjugated and conversions functions.
- [ ] Differential Equation Solver - RK4 - and Order of Convergence.