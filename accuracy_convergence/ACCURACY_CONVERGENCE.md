# Accuracy and convergence

To assess accuracy and convergence, we carried out two tests.

- **a)** Accuracy of the strain and incompatibility against a manufactured solution on the unit square.
- **b)** Mesh convergence of the strain and incompatibility for fixed material profiles.

## a) Known-solution accuracy on the unit square

We choose the exact fields first, then calculate the loads that make them a solution.

On the unit square $\Omega=[0,1]^2$ we choose $u_{\ast}=p_{\ast}=0$ and

```math
E_{i,\ast}=\begin{pmatrix}y^2&xy/2\\ xy/2&x^2+x^4\end{pmatrix}.
```

Since $E=\nabla^S u+E_i$ and $\nabla^S u_{\ast}=0$, the exact total strain is $E_{\ast}=E_{i,\ast}$ and $\mathrm{inc}\thinspace E_{\ast}=3+12x^2$.

The choice $u_{\ast}=0$ gives the exact displacement that the solver should recover throughout the square. The numerical solve uses the manufactured loads below, including the boundary traction.

### Weak form and manufactured loads

We set $\kappa_A=2$, $\mu_A=3$ and $\epsilon_u=\epsilon_p=10^{-6}$. These values give $\lambda_A=\kappa_A-\tfrac{2}{3}\mu_A=2-2=0$, so the stress simplifies to $\mathbb{A} E=2\mu_A E=6E$.

In plane strain, $d=\lambda_D+2\mu_D$ multiplies $\mathrm{inc}\thinspace E_i\thinspace \mathrm{inc}\thinspace \hat E_i$. We choose $d=1+x+x^2$ to test a spatially varying positive coefficient.

To obtain the loads, we evaluate the left-hand side of (42) at $u_{\ast}=p_{\ast}=0$ and $E_{i,\ast}=E_{\ast}$. Following the integration by parts in [Section 9, pp. 521–522](https://journals.sagepub.com/doi/pdf/10.1177/10812865231193427), the displacement term gives the body force $f=-6\mathrm{div}\thinspace E_{\ast}=(-3x,-3y)$ and the traction $g=6E_{\ast}N$, where $N$ is the outward unit normal. The terms involving $\hat E_i$ and $\hat p$ generally remain nonzero, so we prescribe them as two extra sources.

**Equation (42) for the manufactured square.** Find $u,E_i,p$ such that, for every admissible test $(\hat u,\hat E_i,\hat p)$,

```math
\begin{aligned}&\int_\Omega \bigl[6E\cdot(\nabla^S\hat u+\hat E_i)+d\,\mathrm{inc}\, E_i\,\mathrm{inc}\, \hat E_i+\epsilon_u\,u\cdot\hat u+\nabla^S p\cdot\hat E_i+E_i\cdot\nabla^S\hat p-\epsilon_p\,p\cdot\hat p\bigr]\,dx \\ &=\int_\Omega \bigl[f\cdot\hat u+6E_{\ast}\cdot\hat E_i+d\,\mathrm{inc}\, E_{\ast}\,\mathrm{inc}\, \hat E_i+E_{\ast}\cdot\nabla^S\hat p\bigr]\,dx+\int_{\partial\Omega}g\cdot\hat u\,dS.\end{aligned}
```

The extra multiplier load makes the right-hand side of the paper's orthogonality equation (43) nonzero. The aim here is to measure the errors in strain and incompatibility for a known solution with nontrivial incompatibility.

### How to run test a)

From the repository root with Firedrake active, run this command in a fresh checkout.

```bash
python accuracy_convergence/accuracy_square.py --output-dir runs/accuracy_convergence/a
```

[accuracy_square.py](accuracy_square.py#L98) defines the exact fields, gets the loads from [manufactured.py](manufactured.py#L15), then calls the shared solver in [hct.py](../hct.py#L116).  The five input meshes are in [meshes/accuracy_reproduction/a](../meshes/accuracy_reproduction/a/). The run writes the errors against the exact fields to `square.csv` and the checks for each mesh to `results.json`.

The table gives absolute $L^2(\Omega)$ errors against the manufactured solution. We measure $\lVert E_h-E_{\ast}\rVert_{L^2(\Omega)}$ for the computed total strain and $\lVert \mathrm{inc}\thinspace E_{i,h}-\mathrm{inc}\thinspace E_{\ast}\rVert_{L^2(\Omega)}$ for the computed incompatibility.

| Triangles | Spacing $h=1/N$ | Total strain $L^2$ error | Incompatibility $L^2$ error |
|---:|---:|---:|---:|
| 32 | $1/4$ | $2.684\times10^{-3}$ | $2.820\times10^{-2}$ |
| 128 | $1/8$ | $2.609\times10^{-4}$ | $9.055\times10^{-3}$ |
| 512 | $1/16$ | $2.819\times10^{-5}$ | $2.538\times10^{-3}$ |
| 2,048 | $1/32$ | $1.188\times10^{-6}$ | $6.696\times10^{-4}$ |


## b) Mesh refinement with fixed $\theta$

For each of the constant values $\theta=0.001,1,10,100$, we keep the material fixed and solve the mechanical problem once on each mesh. The coefficients are $\mu_A=(1/\mu_0+\theta/k)^{-1}$ and $d=1/\theta$. [Study meshes](../meshes/accuracy_reproduction/b/)

### Norms used in the comparison

We take the difference $F=E_{\mathrm{coarse}}-E_{\mathrm{fine}}$ at the same points on the plate. We measure the strain difference in the $H^{\rm inc}$ norm

```math
\|F\|_{H^{\rm inc},\alpha}
=\sqrt{\|F\|_{L^2}^2+\alpha^4\|\mathrm{inc}\, F\|_{L^2}^2}.
```

For the incompatibility alone we use $\lVert \mathrm{inc}\thinspace F\rVert_{L^2}$. The operator $\mathrm{inc}$ takes two spatial derivatives, so multiplying by $\alpha^2$ puts the incompatibility term in strain units when $\alpha$ is a length.

- **$\alpha=1$** uses the width of the plate as the length scale. The squared incompatibility term has weight $1$.
- **$\alpha=0.1$** uses the radius of the hole as the length scale.

The table covers the last three refinements. The first is global and the other two refine around the hole and along the four bands.

The entries are **relative differences**, expressed as percentages. For each mesh pair we divide by the corresponding norm on the finer mesh.

```math
\frac{\|F\|_{H^{\rm inc},\alpha}}{\|E_{\mathrm{fine}}\|_{H^{\rm inc},\alpha}}
\quad\text{for total strain},\qquad
\frac{\|\mathrm{inc}\, F\|_{L^2}}{\|\mathrm{inc}\, E_{\mathrm{fine}}\|_{L^2}}
\quad\text{for incompatibility}.
```

| Fixed $\theta$ | $H^{\rm inc}$ ($\alpha=1$)<br>49,984 → 199,936 | $H^{\rm inc}$ ($\alpha=1$)<br>199,936 → 215,000 | $H^{\rm inc}$ ($\alpha=1$)<br>215,000 → 230,000 | $H^{\rm inc}$ ($\alpha=0.1$)<br>49,984 → 199,936 | $H^{\rm inc}$ ($\alpha=0.1$)<br>199,936 → 215,000 | $H^{\rm inc}$ ($\alpha=0.1$)<br>215,000 → 230,000 | $\mathrm{inc}\thinspace E$ in $L^2$<br>49,984 → 199,936 | $\mathrm{inc}\thinspace E$ in $L^2$<br>199,936 → 215,000 | $\mathrm{inc}\thinspace E$ in $L^2$<br>215,000 → 230,000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.001 | 0.192% | 0.105% | 0.0567% | 0.192% | 0.105% | 0.0564% | 79.19% | 62.93% | 44.92% |
| 1 | 0.195% | 0.107% | 0.0572% | 0.192% | 0.105% | 0.0564% | 25.98% | 15.09% | 7.49% |
| 10 | 0.195% | 0.106% | 0.0568% | 0.192% | 0.105% | 0.0564% | 23.60% | 11.86% | 5.00% |
| 100 | 0.196% | 0.107% | 0.0572% | 0.194% | 0.106% | 0.0569% | 29.25% | 13.51% | 5.55% |

A small finer-mesh norm can make the relative incompatibility difference large. For $\theta=0.001$ on the 215,000- and 230,000-triangle meshes, the $L^2$ norm of the difference is $6.84\times10^{-7}$ and the finer-mesh norm is $1.52\times10^{-6}$. The ratio is 44.92%. On the same pair with $\theta=1$, the difference is $1.04\times10^{-6}$ and the finer-mesh norm is $1.39\times10^{-5}$, giving 7.49%.
The table in `b/comparison.csv` gives the absolute differences, the norms on the finer mesh and the relative differences for all six pairs.

## Where the results go

The saved results are together in `runs/accuracy_convergence/`.

| Test | Results |
| --- | --- |
| a) Unit square | `a/square.csv` |
| b) Fixed material | `b/comparison.csv` |

Each new solve also saves the mesh and the original Firedrake fields. Test a) writes one file per mesh, for example `square-n4.h5`. Test b) writes `solution.h5` in each solve directory. Both use [the same reader](../notes/STRAIN_ORTHOGONALITY.md#use-a-saved-cycle).

The [mechanical residual check](../README.md#mechanical-residual) applies to both tests. In test b), both solutions must pass before we compare the meshes.

## Run the fixed-material study

Run these commands from the folder containing `hct.py`.

**`study_fixedtheta`** runs the solves and comparisons for test b). This quick check uses the two smallest meshes and $\theta=0.001$ and $1$.

```bash
python accuracy_convergence/accuracy_fixed.py study_fixedtheta --output-dir runs/accuracy_convergence --quick-check
```

Omit `--quick-check` to use all four values on the seven meshes. The study saves results under `runs/accuracy_convergence/b/` and reuses completed solves when you run it again.

**`solve`** computes one solution on a bundled mesh. Here `--profile 1` sets $\theta=1$.

```bash
python accuracy_convergence/accuracy_fixed.py solve --mesh meshes/accuracy_reproduction/b/traction-781.msh --profile 1 --output-dir runs/fixed-781-theta1
```

**`compare`** measures the strain and incompatibility differences between two saved solutions at the same $\theta$. This example uses the `inputs.json` written by the quick check.

```bash
python accuracy_convergence/accuracy_fixed.py compare --inputs runs/accuracy_convergence/b/qualification/781-3124/inputs.json --output runs/fixed-781-3124-comparison.json
```

## Guide to the files in this folder

| File | What it does |
| --- | --- |
| [accuracy_square.py](accuracy_square.py) | Measures the errors in strain and incompatibility on the square. |
| [manufactured.py](manufactured.py) | Computes and checks the loads for the chosen exact solution. |
| [accuracy_fixed.py](accuracy_fixed.py) | Solves on one mesh, compares saved solutions, or runs the full fixed-material study. |
| [hct_overlay.py](hct_overlay.py) | Finds where triangles from the two meshes overlap so we can integrate the field differences. |
| [mesh_reference.json](mesh_reference.json) | Records the meshes and their geometry for the fixed-material study. |
