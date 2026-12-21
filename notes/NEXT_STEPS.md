# Future Work

## Theoretical work

- **Preserve the elasticity complex.** Develop and implement a finite-element discretization that preserves the elasticity complex.

## Software Developments

- **Parallelization.** Implement parallel assembly and solves.
- **Code modularization.** Use one solver driver for 2D and 3D problems on arbitrary meshed domains. Supply the geometry, material data and boundary conditions independently. The selected model provides the operators and weak form for its dimension.
- **Choice of finite elements.** Let the user select among supported combinations of finite-element spaces.

### Proposed parallelization

| Computational step          | Parallelization      |
| --------------------------- | -------------------- |
| Mechanical assembly         | MPI                  |
| Mechanical solve            | MPI with PETSc/MUMPS |
| Local material minimization | OpenMP               |
| Global convergence checks   | MPI reductions       |
