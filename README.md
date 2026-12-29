# Incomplast

This repository contains a Firedrake implementation of the numerical experiments described in the following paper.

> Samuel Amstutz and Nicolas Van Goethem,\
> [***A second-order model of small-strain incompatible elasticity***](https://doi.org/10.1177/10812865231193427), *Mathematics and Mechanics of Solids*, 29(3), 503–530 (2024).

Plus extra numerical studies on [accuracy, convergence](accuracy_convergence/ACCURACY_CONVERGENCE.md) and the respect of the [orthogonality of the Beltrami decomposition](notes/STRAIN_ORTHOGONALITY.md).

The model describes small-strain continua in which the strain field may be incompatible. It takes strain as the primary geometric quantity. The motivation comes from materials with microscopic defects, such as dislocations, that can give rise to incompatibility at the macroscopic scale.

Incomplast implements the same three examples as the [original FreeFEM code](https://github.com/samuel-amstutz/incompatibility). We wrote the traction, necking and inclusion problems  in Firedrake.

## Mathematical background

The incompatibility operator measures the linearized curvature associated with the strain $E$. In three dimensions it takes the form

```math
\mathrm{inc}\, E = \mathrm{Curl}\,\mathrm{Curl}^{\mathsf T}\, E.
```

In the two-dimensional problems considered here, the incompatibility is a scalar field,

```math
\mathrm{inc}\, E = \partial_{xx} E_{yy} + \partial_{yy} E_{xx} - 2\,\partial_{xy} E_{xy}.
```

We decompose the total strain into a compatible part $E_c$ and an incompatible part $E_i$,

```math
E = E_c + E_i, \qquad E_c = \varepsilon(u) = \mathrm{sym}\, \nabla u,
```

where $u$ is the displacement. Since $\mathrm{inc}\thinspace \varepsilon(u)=0$, all the incompatibility of $E$ comes from $E_i$.

The energy contains a classical elastic contribution and a second-order contribution due to incompatibility. In the notation of the paper, these terms are proportional to

```math
A E \cdot E + D\,\mathrm{inc}\, E \cdot \mathrm{inc}\, E,
```

where $A$ is the elasticity tensor and $D$ weights the incompatibility.

For traction and necking, the solver alternates between solving for the mechanical fields and updating the scalar **compatibility modulus** $\theta$ in each triangle. It prescribes fixed material coefficients for the inclusion problem. The output includes the displacement, the signed incompatibility and the squared von Mises stress $\sigma_M^2$.

### Displacement fundamental modelling of Incompatibility vs Strain fundamental modelling of Incompatibility

In conventional small-strain plasticity, we start from the displacement $u$. The total strain $E=\mathrm{sym}\thinspace \nabla u$ is compatible. The material law splits it into elastic and plastic strains, $E=E_e+E_p$. The two parts are generally nonorthogonal. The plastic strain $E_p$ is an internal variable. If it starts at zero, it remains zero until the material reaches its yield threshold and undergoes plastic loading.

In the model of Amstutz and Van Goethem, we start from the strain $E$. Its decomposition $E=E_c+E_i$ follows from geometry. The two parts are orthogonal in $L^2(\Omega)$, a condition the [stabilized formulation](notes/STRAIN_ORTHOGONALITY.md) enforces approximately. The solver computes $u$ and $E_i$ together.

Here the internal variable is the scalar $\theta$. It controls the shear modulus and the energetic cost of incompatibility. With thermal effects neglected, the Clausius–Duhem inequality requires nonnegative mechanical dissipation. Section 8 of the paper uses a maximum dissipation principle to choose how $\theta$ evolves under this constraint.

## Repository structure

```text
Incomplast/
├── README.md
├── config.toml
├── hct.py
├── material.py
├── measure.py
├── accuracy_precision.py
├── precision.c
├── meshes/
│   ├── make_mesh.py         # Netgen mesh generation
│   ├── refine.py            # Mesh loading, tags and local refinement
│   ├── *.msh                # Bundled meshes for the three cases
│   └── accuracy_reproduction/
├── accuracy_convergence/
├── visualization/
├── notes/
│   ├── MODEL_ASSUMPTIONS.md
│   ├── STRAIN_ORTHOGONALITY.md
│   ├── PLOTTING.md
│   ├── IMPLEMENTATION_NOTES.md
│   └── NEXT_STEPS.md
├── .gitignore
└── runs/                    # Local solver results, ignored by Git
```

Start with [config.toml](config.toml) for the case settings and [hct.py](hct.py) for the weak form and solve loop. The scalar material update is in [material.py](material.py). The bundled meshes and both meshing scripts are in [meshes/](meshes/).

The model uses small-strain kinematics. [Model assumptions](notes/MODEL_ASSUMPTIONS.md)

## Run a case

Activate a Firedrake environment with MUMPS. From the folder containing [hct.py](hct.py), run one of the following commands.

```bash
python hct.py --problem traction
python hct.py --problem necking
python hct.py --problem inclusion
```

| Problem | Triangles | Default run |
| --- | ---: | --- |
| Traction | 4,644 | 20 mechanical/material cycles |
| Necking | 6,486 | 50 mechanical/material cycles |
| Inclusion | 16,546 | One fixed-material solve with shear tractions |

The bundled mesh names give the case and the total triangle count, for example `traction-4644.msh`.

For a quick test, select the bundled 237-triangle traction mesh.

```bash
python hct.py --problem traction --cells 237
```

### Choose how to update θ

For traction and necking, each outer cycle solves the mechanical problem and then updates one value of `theta` per triangle. The local iterations refine that value while the mechanical fields stay fixed. The inclusion always uses one fixed-material solve.

To compare the two sampling methods, run these commands one at a time. Both use the same mesh, 20 fixed cycles and up to 30 local iterations per triangle.

```bash
python hct.py --problem traction --sampling barycentre --material-iterations 30 --stopping fixed --cycles 20
python hct.py --problem traction --sampling cell-average --material-iterations 30 --stopping fixed --cycles 20
```

`barycentre` evaluates `Q(E)` and `inc(Ei)**2` at the centre of each triangle. `cell-average` averages each of these quantities over the triangle. We introduced averaging because the strain and incompatibility can vary within a triangle while $\theta$ is constant there.

To make the second command your default, uncomment these lines under `[run]` in [config.toml](config.toml).

```toml
sampling = "cell-average"
material_iterations = 30
stopping = "fixed"
cycles = 20
```

- `--material-iterations 30` allows up to 30 iterations per triangle to find the optimal $\theta$ for the current strain. The update stops when the error bound on $\theta$ falls within the local tolerance. If a triangle reaches the iteration limit first, `--stopping fixed` keeps the current estimate and continues. With `--stopping converged`, the run stops with an error.
- With `--stopping fixed`, `--cycles 20` means 20 outer cycles. With `--stopping converged`, it means at most 20. The solver checks how much $\theta$, strain, incompatibility and the objective change between cycles. It stops early once it confirms convergence, or reports an error if it reaches the limit without converging.

In both cases, every mechanical solve must pass the [mechanical residual check](#mechanical-residual).

#### Presets

`--mode` supplies defaults for these settings. An explicit setting in `[run]` overrides its preset value. The corresponding command-line option takes priority over both.

| Preset | Sampling | Local limit | Stopping |
| --- | --- | ---: | --- |
| `barycentre` (default) | Centre | 30 | Fixed |
| `paper` | Centre | 10 | Fixed |
| `converged` | Cell average | 200 | Convergence checks |

If you omit `cycles`, fixed runs use `paper_cycles` (20 for traction, 50 for necking). Convergence checks use `converged_cycles` (500 for both). The local limit can range from 1 to 200, or 1 to 10 with the original paper update.

We recommend **up to 30 local iterations**. In the first update of the 948-triangle traction test ($\kappa=80$), 298 triangles missed the tolerance with a limit of 10. With the same strain field and a limit of 30, all 948 met it.

To reproduce the original runs, leave the four overrides commented out and use the paper preset. It retains the original Newton–bisection steps.

```bash
python hct.py --problem traction --mode paper
python hct.py --problem necking --mode paper
```

### Inclusion

The default inclusion uses stiffer material coefficients under the same unit shear tractions as the paper. On the bundled mesh, the peak displacement is about 0.81% of the plate width, with positive and negative incompatibility inside the inclusion. The coefficients are in the `[inclusion]` section of `config.toml`.

To run the inclusion with the original paper coefficients, use

```bash
python hct.py --problem inclusion --mode paper --cells 16546 --kappa 0.8 --mu-inside 0.001 --mu-outside 0.3 --d-inside 1e-5 --d-outside 1000
```

### Paper-mode timings

We ran each case once on a single CPU core on Hypericum. For inclusion we used `--problem inclusion --mode paper`. The full command time runs from launch to exit.

| Case | Triangles | Outer cycles | Time reported by `hct.py` | Full command time |
| --- | ---: | ---: | ---: | ---: |
| Traction | 4,644 | 20 | 71.77 s | 74.347 s |
| Necking | 6,486 | 50 | 181.92 s | 184.331 s |
| Inclusion | 16,546 | 1 | 20.02 s | 22.802 s |

## Set the parameters and mesh

Edit `config.toml`, or point `--config` at a TOML file containing just the settings to change. Command-line values take priority. For example, the following selects the 948-triangle input, sets two outer cycles and uses a bulk modulus of 80.

```bash
python hct.py --problem traction --cells 948 --cycles 2 --kappa 80
```

The case tables contain the material constants and the four traction vectors. The corresponding switches include `--mu0`, `--k`, `--theta-min`, `--theta-initial`, `--yield-squared`, and `--left FX FY`. The inclusion uses `--mu-inside`, `--mu-outside`, `--d-inside`, and `--d-outside`. Run `python hct.py --help` for the complete list.

`--cells` selects an exact **starting** triangle count from the case's mesh table. You can add mesh paths to the table or supply `--mesh path.msh`. With both flags, the solver checks the specified mesh's input count. Relative paths in a TOML file are resolved from that file's directory.

## Name new meshes

New mesh names start with `case-BASE-ADDED`. `BASE` counts the triangles after any global refinement, before local refinement. `ADDED` counts the triangles added by the local passes, including the splits needed to keep the mesh conforming. For example, `traction-10000-2000.msh` has 12,000 triangles, and `traction-10000-0.msh` has 10,000 with no local passes. When you refine a mesh already named this way, the added count accumulates.

The bundled study meshes `traction-215000.msh` and `traction-230000.msh` both started from the 199,936-triangle global mesh and added 15,064 and 30,064 triangles locally, respectively. [Accuracy and convergence study](accuracy_convergence/ACCURACY_CONVERGENCE.md)

## Make a traction mesh with Netgen

With Netgen and Firedrake installed in your Python environment, run these commands from the repository root. The first command saves the new mesh alongside the bundled meshes in `meshes/`.

```bash
python meshes/make_mesh.py --maxh 0.06 --global-levels 1 --output-dir meshes
python hct.py --problem traction --mesh meshes/traction-2852-0.msh
```

`--maxh` sets the starting mesh size. The script prints the actual triangle count. Each global refinement level splits every triangle into four. Pass the path printed by the mesh script to `--mesh`. Use `--output meshes/my-traction.msh` in place of `--output-dir meshes` to choose a filename.

## Refine the traction hole and bands

We refine around the hole rim and along the four diagonal bands to resolve concentrations of incompatibility. In a preliminary study of the plate under horizontal traction, we compared two ways to refine the same 948-triangle mesh.

- Two passes around the hole alone gave 2,510 triangles.
- Two passes around the hole and along the bands gave 4,946 triangles.

Both meshes had identical triangles touching the hole. We solved the traction problem on both meshes in paper mode and compared the fields at mechanical solve 20. In the outer parts of the bands, we subtracted the fields at the same physical points and divided the $L^2$ norm of the difference by the corresponding norm on the 4,946-triangle mesh. The relative difference was 33.3% for incompatibility and 5.0% for total strain. The incompatibility field was more sensitive to resolution in the bands.

To build the 4,946-triangle mesh, select the starting mesh with `--cells 948` and apply two local passes in each region with `--hole-levels 2 --band-levels 2`. `--max-cells 5000` caps the total triangle count, and `--mesh-only` saves the mesh for a separate solve.

```bash
python hct.py --problem traction --cells 948 --hole-levels 2 --band-levels 2 --max-cells 5000 --mesh-only
```

The refinement code preserves the polygonal hole and splits neighbouring triangles as needed to keep the mesh conforming. [refine.py](meshes/refine.py)

Set `hole_levels` and `band_levels` in the TOML refinement table or use the flags above. Zero disables marking in that region. The same table holds `rim_radius`, `band_extent`, `band_offset`, `band_slope`, and `band_half_width`, with corresponding hyphenated flags. The optional `max_cells` rejects a pass that would exceed the cap.

With `--mesh-only`, the example saves `meshes/traction-948-3998.msh` and exits before solving. The terminal prints the triangle counts and the saved path. If that filename already exists, choose another destination with `--output-dir`.

Pass the saved path to `hct.py --mesh` for a separate solve. To refine and solve together, omit `--mesh-only`. The refined mesh goes in `meshes/` and the solver results go in `runs/` by default.

## Read the code

| File | What it does |
| --- | --- |
| [hct.py](hct.py) | Runs the traction, necking and inclusion cases with the mixed HCT formulation. |
| [material.py](material.py) | Computes the scalar material update in each cell. |
| [meshes/make_mesh.py](meshes/make_mesh.py) | Generates a traction mesh with Netgen and optionally refines every triangle. |
| [meshes/refine.py](meshes/refine.py) | Reads and writes tagged meshes. The solver calls it to refine the traction hole and bands. |
| [measure.py](measure.py) | Measures the product of the compatible and incompatible strain in the paper traction run. |
| [accuracy_precision.py](accuracy_precision.py) | Calls the C routine when a residual needs extra precision. |
| [precision.c](precision.c) | Computes the mechanical residual in quadruple precision. |
| [ACCURACY_CONVERGENCE.md](accuracy_convergence/ACCURACY_CONVERGENCE.md) | Describes the square test and the fixed-material study. |

### Algorithm overview

1. The material and traction block sets the constants and boundary loads. Traction and necking update one `theta` per triangle. Inclusion prescribes the shear modulus and incompatibility coefficient by cell tag.
2. The equation (42) block builds one stabilized mixed HCT3/CG2/CG2 problem for the incompatible strain, displacement, and vector auxiliary multiplier. Each mechanical solve reassembles with the current material.
3. Each traction or necking cycle starts with a mechanical solve at the current `theta`, which gives the total strain `E = Ei + strain(u)`. The solver then computes two numbers per triangle: `Q(E) = inner(E, E) - tr(E)**2/3` measures strain distortion, and `inc(Ei)**2` is the squared incompatibility. It takes each value at the triangle centre or averages it over the triangle, depending on the sampling rule. With the strain held fixed, it uses these two numbers to minimize the material objective and choose a new `theta` for that triangle.
4. The output computes signed incompatibility from the HCT strain before projecting it for display. For ParaView, `sigma_M_squared` is the average of `4*mu**2*Q(E)` on each triangle. This keeps the squared stress nonnegative.

#### Why we use DG0 for θ

For traction and necking, DG0 assigns one independent degree of freedom to each triangle. Since $\theta$ is constant within a triangle, so is the shear modulus $\mu(\theta)=(1/\mu_0+\theta/k)^{-1}$. We can therefore interpolate $\mu$ directly into DG0 for ParaView and obtain the same value as an $L^2$ projection.

During the material update, we hold the mechanical fields fixed. The material functional contains no gradient $\nabla\theta$ or other term that couples neighboring triangles. This leaves one scalar minimization problem per triangle, which we solve independently using [safeguarded Newton–bisection](notes/IMPLEMENTATION_NOTES.md). This independence will make it easier to parallelize the material update, since each processor can minimize over $\theta$ on its own triangles without waiting for updates on neighboring triangles.

### Mechanical residual

After solving $Ax=b$, we check that $\lVert Ax-b\rVert_2/\lVert b\rVert_2 \leq 10^{-8}$. When $Ax$ and $b$ are nearly equal, rounding can change which side of the tolerance the residual falls on. For example, on the 230,000-triangle mesh with $\theta=0.001$, we measured $1.26\times10^{-8}$ in double precision and $6.03\times10^{-9}$ in quadruple precision for **the same solution**.

For traction, necking, inclusion and the square test, we first compute the residual in double precision. If it lies between $5\times10^{-9}$ and $2\times10^{-8}$, inclusive, we recompute it in quadruple precision. The terminal shows both values. The solver uses the second value plus its rounding error bound for the check. This calculation leaves $x$ unchanged. A separate correction step can improve $x$ using the existing factorization.

The [fixed-material study](accuracy_convergence/ACCURACY_CONVERGENCE.md) always checks both solutions in quadruple precision before comparing meshes.
[accuracy_precision.py](accuracy_precision.py) compiles [precision.c](precision.c) the first time a run needs quadruple precision. This requires GCC and `libquadmath`.

## Open the output

The first solve creates `runs/` by default. Open the `fields.pvd` file in the directory printed by the solver. The paths below apply only if you already have the saved examples.

| Paper case | Saved mechanical stage | ParaView file |
| --- | --- | --- |
| Uniaxial traction | Cycle 20 | `runs/paper-cases/traction/fields.pvd` |
| Necking | Cycle 50 | `runs/paper-cases/necking/fields.pvd` |
| Inclusion | First solve with the baseline coefficients | `runs/paper-cases/inclusion/fields.pvd` |

Each listed `fields.pvd` points to the mesh and field data in a `.vtu` file. Keep its `fields/` subfolder alongside it.

The default solve directory under `runs/` includes the case, the actual triangle count, the local date and time, and a unique suffix. A directory supplied with `--output-dir` uses the name you give it. Open `fields.pvd` in ParaView and color by `incompatibility`. Apply **Warp By Vector** using `displacement` and scale 1 for the displacement at its computed scale. The terminal prints the magnification used for the paper-style display.

`history.csv` records the internal energy and objective at each completed stage. With `--stopping fixed`, `cells_at_local_limit` counts the triangles that reached the iteration limit before meeting the local tolerance.  The paper view uses the last mechanical stage and the material used in that solve. If the [mechanical residual](#mechanical-residual) exceeds the tolerance, the solver reports the failure and saves the fields for inspection.

The terminal summary gives the relative residual of the last mechanical solve and the number of triangles that missed the local tolerance in the last `theta` update. It totals the time spent on mechanical solves and material updates separately. Elapsed time also includes setup, convergence checks and file output. The inclusion has fixed material, so its summary skips the update.

Every new solve writes `solution.h5` in the run directory. It stores the mesh once and saves the original Firedrake fields $E_i$, $u$ and $p$ at each mechanical solve, together with the $\theta$ used in that solve.  For the inclusion it saves $\mu_A$ and $d$ directly. You can [recompute the strain product from a saved cycle](notes/STRAIN_ORTHOGONALITY.md#use-a-saved-cycle) without solving again.

### Scale-1 visualizations

Each figure shows the material field and signed incompatibility $\mathrm{inc}\thinspace E$ on the computed deformation $X+u(X)$ at scale $s=1$. The fixed-material inclusion shows $1/d$ because $d$ is prescribed directly. [Visualization folder](visualization/)

The traction and necking figures use `--mode paper` and show the saved $\theta$ on a linear color scale, as in Figures 1 and 2 of the original paper. Their incompatibility panels use the Firedrake value sampled at the center of each triangle, as in the earlier ParaView views. Red marks positive incompatibility and blue marks negative incompatibility.

- [Uniaxial traction, cycle 20](visualization/traction.png)
- [Necking, cycle 50](visualization/necking.png)
- [Inclusion, fixed-material solve](visualization/inclusion.png)

The [plotting notes](notes/PLOTTING.md) list the files and commands for generating the figures.

The orthogonality check and its reproduction steps are documented in [Strain orthogonality in the traction run](notes/STRAIN_ORTHOGONALITY.md).

## Accuracy and convergence

Both tests use the shared solver and the included meshes. The study guide gives the commands and results. [Accuracy and convergence study](accuracy_convergence/ACCURACY_CONVERGENCE.md)

- **a) Unit square.** Measure the absolute $L^2$ errors in strain and incompatibility against a manufactured polynomial strain with a quartic component and exact incompatibility $3+12x^2$.
- **b) Fixed material.** Compare four constant values of $\theta$ on successive meshes. Measure the difference in total strain in the $H^{\rm inc}$ norm with $\alpha=1$ and $\alpha=0.1$, and the difference in $\mathrm{inc}\thinspace E$ in the $L^2$ norm. Each relative difference uses the finer mesh as reference.

For reproduction from zero, start with test a) from the repository root with Firedrake active.

```bash
python accuracy_convergence/accuracy_square.py --output-dir runs/accuracy_convergence/a
```

## New implementations relative to the original paper

The original numerical examples appear in Section 11. [Amstutz and Van Goethem (2024)](https://journals.sagepub.com/doi/full/10.1177/10812865231193427)

- **Global mesh refinement** for the Netgen traction mesh.
- **Incompatibility-guided local refinement** around the traction hole and along the four bands observed in the pilot study.
- **Safeguarded Newton–bisection** for the local material update.

[Implementation notes](notes/IMPLEMENTATION_NOTES.md) explain these methods. [Future Work](notes/NEXT_STEPS.md) lists the theoretical and software work planned for the project.

## Acknowledgements

We thank **Francis Aznaran** for writing and sharing the implementation that served as the starting point for Incomplast. [FAznaran on GitHub](https://github.com/FAznaran)

We thank **Pengkun Xu** for sharing code from which we adapted NumPy optimizations for Incomplast. [Firedrake-Argyris-Plasticity on GitHub](https://github.com/pkkxuu/Firedrake-Argyris-Plasticity)

We thank Google for supporting this project through its [Antigravity for Science programme](https://antigravity.google/use-cases/science/).

We acknowledge the support of CEMS.UL, the Center for Mathematical Studies at Ciências, ULisboa, funded by Fundação para a Ciência e a Tecnologia (FCT) under grants [UID/04561/2025](https://doi.org/10.54499/UID/04561/2025) and [UID/PRR/04561/2025](https://doi.org/10.54499/UID/PRR/04561/2025). Leonardo De Carlo acknowledges FCT support through his CEEC Individual contract **2024.11679.CEECIND**.

The [previous version](https://github.com/leodecarlo/Incomplast/tree/previous-version) is available on its own branch.

Leonardo De Carlo administers the computing resources at CEMS.UL. He secured CEMS.UL's access to Claude Team for Scientists and administers its Claude Team workspace.
