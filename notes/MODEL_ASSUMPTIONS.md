# Small-strain kinematics

The model uses the small-strain approximation. It computes the **compatible part** $E_c$ of the total strain from the displacement $u$ on the reference geometry.

```math
E = E_c + E_i,\qquad
E_c=\varepsilon(u)=\mathrm{sym}\, \nabla u
=\frac12\left(\nabla u+(\nabla u)^{\mathsf T}\right).
```

$E_i$ is the **incompatible part** of the total strain, a symmetric tensor field. In the paper's exact strain decomposition, it is $L^2$-orthogonal to every compatible strain $\varepsilon(v)$, so $\int_\Omega E_i:\varepsilon(v)\thinspace dx=0$ for every admissible vector test field $v$. Under traction boundary conditions, integration by parts gives the equivalent conditions for this exact decomposition

```math
\mathrm{div}\, E_i=0 \quad\text{in }\Omega,\qquad
E_i n=0 \quad\text{on }\partial\Omega,
```

where $n$ is the outward unit normal. Incomplast enforces a stabilized version of the orthogonality condition in its mixed formulation.

For the displacement map $X\mapsto X+u(X)$, the Green–Lagrange strain of that map is

```math
E_{\mathrm{GL}}=\varepsilon(u)+\frac12(\nabla u)^{\mathsf T}\nabla u.
```

The compatible strain uses the linear term. This approximation is appropriate when displacement gradients are small enough that the quadratic term is negligible in the regions of interest.

ParaView's **Warp By Vector** draws $X+s\thinspace u(X)$ with display scale $s$. Use the unscaled displacement gradients (i.e. $s=1$) to assess the small-strain assumption for the computed solution.
