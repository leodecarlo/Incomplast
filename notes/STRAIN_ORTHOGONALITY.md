# Strain orthogonality in the traction run

In Section 9 of the paper the total strain is $E=\nabla^S u+E_i$. Here $u$ is the displacement, $\nabla^S u$ is its symmetric gradient and gives the compatible strain, and $E_i$ is the incompatible strain. The dot between two strain tensors means the sum of the products of corresponding components. The two strain parts are $L^2$-orthogonal when the integral of $E_i\cdot\nabla^S u$ over the plate $\Omega$ is zero.

## The multiplier equation

Equation (42) solves for $u$, $E_i$, and the auxiliary vector multiplier $p$. Its test functions are $\hat{u}$, $\hat{E}_i$, and $\hat{p}$. Set $\hat{u}=0$ and $\hat{E}_i=0$ and leave $\hat{p}$ arbitrary. The load terms vanish along with all terms containing the first two test functions, leaving the multiplier equation in (43). [Paper, Section 9, p. 522](https://journals.sagepub.com/doi/pdf/10.1177/10812865231193427)

```math
\int_\Omega \bigl(E_i\cdot\nabla^S\hat{p}-\epsilon_p\,p\cdot\hat{p}\bigr)\,dx=0
\qquad\text{for every admissible }\hat{p}.
```

In (42), the displacement $u$ and the multiplier test $\hat{p}$ belong to the same vector $H^1$ space. In the two-dimensional solver they also use the same continuous quadratic finite-element space. The computed displacement is therefore an admissible test. Choosing $\hat{p}=u$ gives

```math
\underbrace{\int_\Omega E_i\cdot\nabla^S u\,dx}_{\text{signed integral in the table}}
= \underbrace{\epsilon_p\int_\Omega p\cdot u\,dx}_{\text{stabilization contribution}}.
```

The script computes the left side directly from the two strain fields and evaluates the right side using $p$ and $u$ from the same solve. Setting $\epsilon_p=0$ in the multiplier equation gives exact $L^2$ orthogonality. With $\epsilon_p=10^{-6}$ in this run, both sides are about $-1.264\times10^{-9}$ at cycle 20. They agree within $1.3\times10^{-21}$ across the three measured cycles.

## Reproduce the table and read the chart

The reproduction script runs the 4,644-triangle paper-mode traction case. It measures the strain product just after the mechanical solves at cycles 5, 15, and 20 and saves `strain-product.csv` and `strain-product.pvd` in the run directory. [Measurement script](../measure.py)

The second column integrates the signed product over the plate. The RMS in the third column measures the typical local magnitude by squaring the product before averaging over the plate area $|\Omega|$ and taking the square root.

```math
\left(\frac{1}{|\Omega|}\int_\Omega (E_i\cdot\nabla^S u)^2\,dx\right)^{1/2}
```

| Mechanical cycle | Integral over the plate | Typical local magnitude (RMS) |
| ---: | ---: | ---: |
| 5 | $-1.16\times10^{-9}$ | $3.70\times10^{-6}$ |
| 15 | $-1.25\times10^{-9}$ | $8.48\times10^{-6}$ |
| 20 | $-1.26\times10^{-9}$ | $9.46\times10^{-6}$ |

Each triangle in the figure is colored by the average of $E_i\cdot\nabla^S u$ over that triangle. Red and blue show positive and negative values. Those contributions nearly cancel in the signed integral even as the RMS grows. All three panels share a color scale and show the computed deformation $x+u(x)$ at scale 1. These averages are for display. Paper mode samples the inputs to the material update at triangle centers. [Strain product figure](../visualization/traction-strain-product.png)

In ParaView, open `strain-product.pvd`, apply **Warp By Vector** with `displacement` at scale 1, and color by `strain_inner_product`.

## Use a saved cycle

To recompute the signed integral at cycle 5, replace the path below with the `solution.h5` from your run. Run this in Python from the folder containing [hct.py](../hct.py).

```python
import firedrake as fd
from hct import load_solution, strain

s = load_solution("runs/traction-example/solution.h5", cycle=5)
print(fd.assemble(fd.inner(s.Ei, strain(s.u)) * s.dx))
```
