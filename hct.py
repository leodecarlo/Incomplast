"""Section 11 examples using the stabilized mixed HCT formulation (42)."""

import argparse
import csv
from datetime import datetime
import math
import os
from pathlib import Path
import tempfile
from time import perf_counter
import tomllib

# These command-line options belong to argparse.
os.environ.setdefault("FIREDRAKE_DISABLE_OPTIONS_LEFT", "1")

import firedrake as fd
from firedrake.output import VTKFile
import numpy as np

from accuracy_precision import GATE as RESIDUAL_TOL, quad_check
from material import ITERATION_LIMITS, update_material
from meshes.refine import label_exterior, load_mesh


HERE = Path(__file__).resolve().parent
PAPER_DISPLAY_SCALE = {"traction": 10, "necking": 5}
RESIDUAL_RECHECK = (RESIDUAL_TOL / 2, 2 * RESIDUAL_TOL)
KKT_TOL = 1e-6
FIELD_CHANGE_TOL = 1e-5


def tensor(parts):
    xx, yy, xy = parts[:3]
    return fd.as_tensor(((xx, xy), (xy, yy)))


def strain(u):
    return fd.sym(fd.grad(u))


def inc(Ei):
    return Ei[1, 1].dx(0).dx(0) + Ei[0, 0].dx(1).dx(1) - 2*Ei[0, 1].dx(0).dx(1)


def Q(E):
    # Squared 3D deviatoric norm for the 2D strain embedded with E_zz = 0.
    return fd.inner(E, E) - fd.tr(E)**2/3


def relative(value, scale):
    return value/scale if scale else (0.0 if value == 0 else float("inf"))


def residual(A, state, load, ksp=None):
    """Check relative equilibrium, using extra precision near the tolerance."""
    with state.dat.vec as x, load.dat.vec_ro as b:
        r = b.duplicate()
        load_norm = b.norm()

        def measure():
            A.mult(x, r)
            r.aypx(-1.0, b)
            ordinary = relative(r.norm(), load_norm)
            if RESIDUAL_RECHECK[0] <= ordinary <= RESIDUAL_RECHECK[1]:
                # Recheck the same x before deciding whether to correct it.
                defect, value, bound = quad_check(A, x, b)
                r.array[:] = -defect  # The correction solves A delta = b - Ax.
                print(f"  Residual near tolerance: double {ordinary:.3e}, "
                      f"quadruple upper bound {value + bound:.3e}")
                return value + bound
            return ordinary

        best_error = measure()
        if ksp is not None and best_error > RESIDUAL_TOL / 2:
            delta, best = b.duplicate(), x.copy()
            try:
                for _ in range(3):
                    ksp.solve(r, delta)
                    if ksp.getConvergedReason() <= 0:
                        break
                    x.axpy(1.0, delta)
                    error = measure()
                    if error < best_error:
                        best_error = error
                        x.copy(best)
                    if best_error <= RESIDUAL_TOL / 2:
                        break
            finally:
                best.copy(x)
        return best_error


class Mechanics:
    """The baseline mixed form and mechanical solve shared by the tests."""

    def __init__(self, mesh, kappa, mu, d, *, quadrature_degree=8,
                 eps_u=1e-6, eps_p=1e-6):
        self.mesh = mesh
        H = fd.FunctionSpace(mesh, "HCT", 3)
        U = fd.VectorFunctionSpace(mesh, "CG", 2)
        self.W = H*H*H*U*U
        self.state = fd.Function(self.W)
        quad = {"quadrature_degree": quadrature_degree}
        self.dx = fd.dx(domain=mesh, metadata=quad)
        self.ds = fd.ds(domain=mesh, metadata=quad)
        self.eps_u, self.eps_p = fd.Constant(eps_u), fd.Constant(eps_p)
        self.tests = fd.TestFunctions(self.W)

        # Equation (42). Ei and Fi are symmetric tensors, p and q are vectors.
        trial = fd.TrialFunctions(self.W)
        Ei_trial, Fi = tensor(trial), tensor(self.tests)
        u_trial, p_trial = trial[3:]
        v, q = self.tests[3:]
        E_trial = Ei_trial + strain(u_trial)
        stress = 2*mu*E_trial + (kappa - 2*mu/3)*fd.tr(E_trial)*fd.Identity(2)
        self.a = (fd.inner(stress, Fi + strain(v))
                  + d*inc(Ei_trial)*inc(Fi)
                  + self.eps_u*fd.inner(u_trial, v) + fd.inner(strain(p_trial), Fi)
                  + fd.inner(Ei_trial, strain(q)) - self.eps_p*fd.inner(p_trial, q))*self.dx

        self.kappa, self.mu, self.d = kappa, mu, d
        self.quadrature_degree = quadrature_degree

    def traction(self, displacement, args):
        loads = {tag: vector for tag, vector in enumerate(
            (args.left, args.right, args.top, args.bottom), 1) if any(vector)}
        if not loads:
            return fd.inner(fd.Constant((0., 0.)), displacement)*self.dx
        return sum(fd.inner(fd.as_vector(t), displacement)*self.ds(tag) for tag, t in loads.items())

    def set_load(self, L, *, options_prefix=None):
        self.L = L
        self.load = fd.assemble(L)
        problem = fd.LinearVariationalProblem(self.a, L, self.state, constant_jacobian=False)
        self.solver = fd.LinearVariationalSolver(problem, options_prefix=options_prefix,
            solver_parameters={
                "mat_type": "aij", "ksp_type": "preonly", "pc_type": "lu",
                "pc_factor_mat_solver_type": "mumps",
            })

    def solve(self, residual_check=residual):
        self.solver.solve()
        ksp = self.solver.snes.getKSP()
        if ksp.getConvergedReason() <= 0:
            raise RuntimeError("MUMPS solve did not succeed")
        A, _ = ksp.getOperators()
        return residual_check(A, self.state, self.load, ksp)

    def fields(self, state=None):
        parts = fd.split(self.state if state is None else state)
        Ei = tensor(parts)
        u, p = parts[3:]
        return Ei, u, p, Ei + strain(u), inc(Ei)


_FIELD_NAMES = ("Ei_xx", "Ei_yy", "Ei_xy", "displacement", "auxiliary_multiplier")


def _layout(mesh):
    """Check that the same serial degrees of freedom describe the same basis on reload."""
    from hashlib import sha256

    digest = sha256()
    spaces = (mesh.coordinates.function_space(), fd.FunctionSpace(mesh, "HCT", 3),
              fd.VectorFunctionSpace(mesh, "CG", 2), fd.FunctionSpace(mesh, "DG", 0))
    for array in (mesh.coordinates.dat.data_ro, mesh.cell_sizes.dat.data_ro,
                  mesh.topology.entity_orientations, *(V.cell_node_map().values for V in spaces)):
        digest.update(array.tobytes())
    return digest.hexdigest()


def save_solution(file, model, error, *, cycle=1, stage="mechanical", theta=None, options=None):
    """Save each mechanical state with the material used to solve it."""
    mesh = model.mesh
    root = file.h5pyfile
    if "cycles" not in root:
        file.save_mesh(mesh)
        # Vertex derivatives in the HCT basis are scaled by these mesh sizes.
        file.save_function(mesh.cell_sizes, name="hct_cell_sizes")
        root.attrs.update(mesh_name=mesh.name, layout=_layout(mesh), kappa=float(model.kappa),
                          eps_u=float(model.eps_u), eps_p=float(model.eps_p),
                          quadrature_degree=model.quadrature_degree)
        if options is not None:
            root.attrs.update(problem=options.problem, mode=options.mode)
        else:
            root.attrs.update(problem="square", mode="manufactured")
        if theta is None:
            # Inclusion has tagged DG0 coefficients. The square uses a quadratic d.
            for name, value in (("mu", model.mu), ("d", model.d)):
                if not isinstance(value, fd.Function):
                    value = fd.Function(fd.FunctionSpace(mesh, "CG", 2)).interpolate(value)
                file.save_function(value, name=name)
        else:
            root.attrs.update(mu0=options.mu0, k=options.k)
            if options.mode != "fixed":  # The fixed-theta study has no material updates.
                root.attrs.update(sampling=options.sampling, stopping=options.stopping,
                                  material_iterations=options.material_iterations, cycles=options.cycles)
        root.create_group("cycles")

    # Firedrake's standard HCT export projects each macroelement onto a single
    # cubic. Store the original degrees of freedom instead, with their layout.
    group = root.create_group(f"cycles/{cycle}/{stage}")
    for name, field in zip(_FIELD_NAMES, model.state.subfunctions, strict=True):
        group.create_dataset(name, data=field.dat.data_ro)
    if theta is not None:
        group.create_dataset("theta", data=theta.dat.data_ro)
    group.attrs["relative_residual"] = error
    root.flush()


def load_solution(path, cycle=None, stage=None):
    """Recover a mechanical snapshot, defaulting to the last solve of the last cycle."""
    with fd.CheckpointFile(str(path), "r") as file:
        # Release the HDF5 groups before Firedrake closes its file handle.
        return _read_solution(file, cycle, stage)


def _read_solution(file, cycle, stage):
    from types import SimpleNamespace

    root = file.h5pyfile
    meta = root.attrs
    mesh = file.load_mesh(name=meta["mesh_name"])
    mesh.cell_sizes = file.load_function(mesh, "hct_cell_sizes")
    if _layout(mesh) != meta["layout"]:
        raise ValueError("The saved HCT basis or mesh ordering differs from this installation")
    if cycle is None:
        cycle = max(map(int, root["cycles"]))
    solves = root[f"cycles/{cycle}"]
    if stage is None:
        stage = "final_mechanical" if "final_mechanical" in solves else "mechanical"
    group = solves[stage]
    H = fd.FunctionSpace(mesh, "HCT", 3)
    U = fd.VectorFunctionSpace(mesh, "CG", 2)

    def field(name, space):
        f = fd.Function(space, name=name)
        f.dat.data[:] = group[name][...]
        return f

    Ei = tensor([field(name, H) for name in _FIELD_NAMES[:3]])
    u = field("displacement", U)
    p = field("auxiliary_multiplier", U)
    theta = None
    if "theta" in group:
        theta = field("theta", fd.FunctionSpace(mesh, "DG", 0))
        mu, d = 1/(1/meta["mu0"] + theta/meta["k"]), 1/theta
    else:
        mu, d = file.load_function(mesh, "mu"), file.load_function(mesh, "d")
    dx = fd.dx(domain=mesh, metadata={"quadrature_degree": int(meta["quadrature_degree"])})
    return SimpleNamespace(problem=meta["problem"], mode=meta["mode"], mesh=mesh,
                           sampling=meta.get("sampling"), stopping=meta.get("stopping"),
                           material_iterations=meta.get("material_iterations"), cycles=meta.get("cycles"),
                           cycle=cycle, stage=stage, dx=dx, Ei=Ei, u=u, p=p,
                           E=Ei + strain(u), theta=theta, mu=mu, d=d, kappa=meta["kappa"],
                           eps_u=meta["eps_u"], eps_p=meta["eps_p"],
                           relative_residual=group.attrs["relative_residual"])


def parse_options(argv=None):
    cases = ("traction", "necking", "inclusion")
    sampling_rules = ("barycentre", "cell-average")
    stopping_rules = ("fixed", "converged")
    edges = ("left", "right", "top", "bottom")
    evolving = ("mu0", "k", "theta_min", "theta_initial", "yield_squared")
    fixed = ("mu_inside", "mu_outside", "d_inside", "d_outside")
    refinement_sizes = ("rim_radius", "band_extent", "band_offset",
                        "band_slope", "band_half_width")
    refinement_counts = ("hole_levels", "band_levels", "max_cells")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="Override values in the bundled config.toml")
    parser.add_argument("--problem", choices=cases)
    parser.add_argument("--mode", choices=tuple(ITERATION_LIMITS),
                        help="Preset for sampling, local iterations and stopping. Paper uses the original update.")
    parser.add_argument("--sampling", choices=sampling_rules,
                        help="Evaluate each material input at the triangle centre or average it over the triangle")
    parser.add_argument("--stopping", choices=stopping_rules,
                        help="Run a fixed number of cycles or check convergence with --cycles as the cap")
    parser.add_argument("--cycles", type=int, help="Fixed number of cycles or convergence cap")
    parser.add_argument("--material-iterations", type=int, help="Maximum local iterations per triangle per theta update")
    parser.add_argument("--cells", type=int, help="Exact input triangle count, before local refinement")
    parser.add_argument("--mesh", type=Path, help="Select a mesh file directly")
    parser.add_argument("--output-dir", type=Path,
                        help="Mesh destination or new directory for solve results")
    parser.add_argument("--mesh-only", action=argparse.BooleanOptionalAction,
                        help="Save the mesh in meshes/ by default and skip the solve")
    for key in ("kappa", "eps_u", "eps_p", *evolving, *fixed, *refinement_sizes):
        parser.add_argument("--" + key.replace("_", "-"), type=float)
    for key in refinement_counts:
        parser.add_argument("--" + key.replace("_", "-"), type=int)
    for edge in edges:
        parser.add_argument("--" + edge, type=float, nargs=2, metavar=("FX", "FY"),
                            help=f"Traction vector on the {edge} edge")
    cli = parser.parse_args(argv)

    case_types = {"kappa": float, "cells": int, "meshes": dict,
                  "paper_cycles": int, "converged_cycles": int,
                  **dict.fromkeys(edges, list)}
    types = {
        "run": {"problem": str, "mode": str, "sampling": str, "stopping": str,
                "cycles": int, "cells": int,
                "material_iterations": int, "barycentre_material_iterations": int,
                "paper_material_iterations": int, "converged_material_iterations": int,
                "mesh": Path, "output_dir": Path,
                "mesh_only": bool, "eps_u": float, "eps_p": float},
        "traction": {**case_types, **dict.fromkeys(evolving, float)},
        "necking": {**case_types, **dict.fromkeys(evolving, float)},
        "inclusion": {**case_types, **dict.fromkeys(fixed, float)},
        "refinement": {**dict.fromkeys(refinement_counts, int),
                       **dict.fromkeys(refinement_sizes, float)},
    }
    settings = {section: {} for section in types}

    def finite_number(value):
        return type(value) in (float, int) and math.isfinite(value)

    def mesh_catalog(value, directory):
        if not isinstance(value, dict):
            raise ValueError("meshes must be a table of triangle counts and paths")
        result = {}
        for count, path in value.items():
            if not count.isdecimal() or int(count) <= 0 or type(path) is not str or not path:
                raise ValueError("meshes requires positive triangle counts and non-empty paths")
            if int(count) in result:
                raise ValueError(f"duplicate mesh count {count}")
            result[int(count)] = (directory / path).resolve()
        return result

    def read_config(path):
        path = path.resolve()
        try:
            with path.open("rb") as stream:
                data = tomllib.load(stream)
            for section, values in data.items():
                if section not in types or not isinstance(values, dict):
                    raise ValueError(f"invalid section {section!r}")
                for key, value in values.items():
                    kind = types[section].get(key)
                    if kind is None:
                        raise ValueError(f"unknown setting {section}.{key}")
                    if kind is dict:
                        catalog = mesh_catalog(value, path.parent)
                        settings[section].setdefault(key, {}).update(catalog)
                        continue
                    if kind is Path and type(value) is str and value:
                        value = (path.parent / value).resolve()
                    elif kind is float and finite_number(value):
                        value = float(value)
                    elif kind is list and type(value) is list and len(value) == 2 and all(
                            finite_number(component) for component in value):
                        pass
                    elif kind in (float, Path, list) or type(value) is not kind:
                        raise ValueError(f"invalid value for {section}.{key}")
                    settings[section][key] = value
        except (OSError, ValueError, OverflowError) as error:
            parser.error(f"{path}: {error}")

    read_config(HERE / "config.toml")
    if cli.config is not None:
        read_config(cli.config)
    run = settings["run"]
    problem, mode = cli.problem or run.get("problem"), cli.mode or run.get("mode")
    if problem not in cases or mode not in ITERATION_LIMITS:
        parser.error("Choose a valid problem and mode")
    case = settings[problem]
    values = {**run, **case, **settings["refinement"]}
    values.update(problem=problem, mode=mode)
    if problem == "inclusion":
        # Shared theta settings in [run] do not apply to a fixed-material solve.
        for key in ("sampling", "stopping", "material_iterations", "cycles"):
            values.pop(key, None)
    values.update({key: value for key, value in vars(cli).items() if value is not None})

    def require(key):
        if key not in values:
            parser.error(f"Missing setting {key}")
        return values[key]

    # Each explicit setting overrides just that part of the preset.
    values.setdefault("sampling", "cell-average" if mode == "converged" else "barycentre")
    values.setdefault("stopping", "converged" if mode == "converged" else "fixed")
    if values["sampling"] not in sampling_rules:
        parser.error("Use sampling = 'barycentre' or 'cell-average'")
    if values["stopping"] not in stopping_rules:
        parser.error("Use stopping = 'fixed' or 'converged'")
    if "cycles" not in values:
        values["cycles"] = require("paper_cycles" if values["stopping"] == "fixed" else "converged_cycles")
    cycles = require("cycles")
    if cycles < 1 or (problem == "inclusion" and cycles != 1):
        parser.error("Use a positive cycle count and exactly one cycle for inclusion")
    if "material_iterations" not in values:
        values["material_iterations"] = require(f"{mode}_material_iterations")
    if not 1 <= values["material_iterations"] <= ITERATION_LIMITS[mode]:
        parser.error(f"Use 1–{ITERATION_LIMITS[mode]} material iterations in {mode} mode")
    physical, unused = (fixed, evolving) if problem == "inclusion" else (evolving, fixed)
    if any(getattr(cli, key) is not None for key in unused):
        parser.error("Some command-line material parameters are for a different problem")
    for key in ("kappa", "eps_u", "eps_p", *physical):
        if not finite_number(require(key)) or values[key] <= 0:
            parser.error(f"{key} must be finite and positive")
    if problem != "inclusion" and values["theta_initial"] < values["theta_min"]:
        parser.error("theta_initial must be at least theta_min")
    for edge in edges:
        if not all(finite_number(value) for value in require(edge)):
            parser.error(f"{edge} traction must have finite components")

    for key in ("hole_levels", "band_levels"):
        if require(key) < 0:
            parser.error(f"{key} must be nonnegative")
    if problem != "traction" and (values["hole_levels"] or values["band_levels"]):
        parser.error("Local hole and band refinement is available for traction only")
    for key in refinement_sizes:
        if not finite_number(require(key)):
            parser.error(f"{key} must be finite")
    if any(values[key] < 0 for key in ("rim_radius", "band_extent", "band_half_width")):
        parser.error("Refinement radii, extents and widths must be nonnegative")
    if values.get("max_cells") is not None and values["max_cells"] < 1:
        parser.error("max_cells must be positive")

    mesh = cli.mesh if cli.mesh is not None else (run.get("mesh") if cli.cells is None else None)
    cells = cli.cells if cli.cells is not None else (run.get("cells") if cli.mesh is None else None)
    if mesh is None:
        if cells is None:
            cells = case.get("cells")
        catalog = case.get("meshes", {})
        if cells not in catalog:
            choices = ", ".join(str(count) for count in sorted(catalog))
            parser.error(f"No {problem} mesh with {cells} triangles. Catalog counts: {choices}. "
                         "You can also supply --mesh.")
        mesh = catalog[cells]
    if cells is not None and cells < 1:
        parser.error("cells must be a positive triangle count")
    mesh = mesh.resolve()
    if not mesh.is_file():
        parser.error(f"Mesh file does not exist: {mesh}")
    values.update(mesh=mesh, cells=cells, output_dir=values.get("output_dir"),
                  mesh_only=values.get("mesh_only", False), max_cells=values.get("max_cells"))
    return argparse.Namespace(**values)


def main(argv=None, *, observe=None, observe_mechanics=None, options_prefix=None,
         residual_check=residual):
    args = parse_options(argv)
    if fd.COMM_WORLD.size != 1:
        raise SystemExit("Run this baseline with one MPI rank")
    inclusion = args.problem == "inclusion"
    fixed_cycles = args.stopping == "fixed"
    cycles = args.cycles
    start = perf_counter()
    height = 0.5 if args.problem == "necking" else 1.0
    mesh = load_mesh(args.mesh, height)
    input_cells = mesh.num_cells()
    if args.cells is not None and input_cells != args.cells:
        raise SystemExit(f"{args.mesh} has {input_cells} triangles, expected {args.cells}")

    refined = bool(args.hole_levels or args.band_levels)
    if refined:
        from meshes.refine import refine_mesh

        try:
            mesh, levels = refine_mesh(mesh, args)
        except ValueError as error:
            raise SystemExit(str(error)) from error
        mesh = label_exterior(mesh, height)
        for level in levels:
            print(f"Refinement pass {level['level']}, "
                  f"{level['parent_cells']} to {level['cells']} triangles "
                  f"({level['marked_hole']} hole and {level['marked_bands']} band marks)",
                  flush=True)

    triangle_count = mesh.num_cells()
    output = args.output_dir
    if args.mesh_only:
        output = output or HERE / "meshes"
    elif output is None:
        runs = HERE/"runs"
        runs.mkdir(exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        prefix = f"{args.problem}-{triangle_count}tri-{stamp}-"
        output = Path(tempfile.mkdtemp(prefix=prefix, dir=runs))
    else:
        output.mkdir(parents=True, exist_ok=False)
    print(f"{args.problem}, {triangle_count} triangles. Output in {output.resolve()}", flush=True)

    if refined or args.mesh_only:
        from meshes.refine import mesh_base_count, mesh_filename, save_mesh, save_refined_mesh

        mesh_dir = output if args.mesh_only else HERE / "meshes"
        mesh_dir.mkdir(parents=True, exist_ok=True)
        base_cells = mesh_base_count(args.problem, args.mesh, input_cells)
        mesh_path = mesh_dir / mesh_filename(args.problem, base_cells, triangle_count - base_cells)
        if args.mesh_only:
            try:
                save_mesh(mesh, mesh_path)
            except FileExistsError:
                raise SystemExit(f"Mesh already exists at {mesh_path.resolve()}. "
                                 "Choose another destination with --output-dir.") from None
            print(f"Saved mesh to {mesh_path.resolve()}", flush=True)
            return

        mesh_path, saved = save_refined_mesh(mesh, mesh_path)
        message = "Saved mesh to" if saved else "Using saved mesh at"
        print(f"{message} {mesh_path.resolve()}", flush=True)

    if not inclusion:
        print(f"Theta update: {args.sampling} sampling, up to {args.material_iterations} local iterations per triangle.")
        print(f"Outer loop: {cycles} fixed cycles." if fixed_cycles else
              f"Outer loop: check convergence after each update, up to {cycles} cycles.")

    DG0 = fd.FunctionSpace(mesh, "DG", 0)
    dx = fd.dx(domain=mesh, metadata={"quadrature_degree": 8})
    cell_test = fd.TestFunction(DG0)
    cell_area = fd.assemble(cell_test*dx).dat.data_ro.copy()

    # Material and traction data. Tags 1, 2, 3, 4 are left, right, top, bottom.
    kappa = fd.Constant(args.kappa)
    theta = None
    if inclusion:
        inside = fd.assemble(cell_test*dx(1)).dat.data_ro.copy()
        outside = fd.assemble(cell_test*dx(2)).dat.data_ro.copy()
        mask = inside/cell_area > 0.5
        if (not mask.any() or mask.all()
                or not np.allclose(inside, cell_area*mask, rtol=1e-12, atol=0)
                or not np.allclose(outside, cell_area*~mask, rtol=1e-12, atol=0)):
            raise ValueError("Inclusion requires fitted cell tags 1 (inside) and 2 (outside)")
        mu, d = fd.Function(DG0), fd.Function(DG0)
        mu.dat.data[:] = np.where(mask, args.mu_inside, args.mu_outside)
        d.dat.data[:] = np.where(mask, args.d_inside, args.d_outside)
    else:
        mu0, k, theta_min = args.mu0, args.k, args.theta_min
        gamma = args.yield_squared/(4*k)
        theta = fd.Function(DG0, name="theta").assign(args.theta_initial)
        mu, d = 1/(1/mu0 + theta/k), 1/theta
    model = Mechanics(mesh, kappa, mu, d, eps_u=args.eps_u, eps_p=args.eps_p)
    model.set_load(model.traction(model.tests[3], args), options_prefix=options_prefix)
    state = model.state
    Ei, u, p, E, incompatibility = model.fields()
    internal_form = (kappa/2*fd.tr(E)**2 + mu*Q(E) + d/2*incompatibility**2)*dx
    work_form = model.traction(u, args)
    cost_form = None if inclusion else gamma*theta*dx

    def cell_values(expression):
        if args.sampling == "barycentre":
            return fd.Function(DG0).interpolate(expression).dat.data_ro.copy()
        return fd.assemble(expression*cell_test*dx).dat.data_ro.copy()/cell_area

    def minimize_theta(q_values, inc2_values):
        return update_material(q_values, inc2_values, mu0=mu0, k=k, gamma=gamma,
                               theta_min=theta_min, mode=args.mode,
                               max_iterations=args.material_iterations)

    def material_stationarity(q_values, inc2_values):
        # KKT violation for theta >= theta_min.
        t = theta.dat.data_ro.astype(np.longdouble)
        slope = gamma - k*q_values/(t + k/mu0)**2 - inc2_values/(2*t**2)
        return float(np.max(np.where(t == theta_min, np.maximum(-slope, 0), abs(slope))))

    def l2(field):
        return float(fd.assemble(fd.inner(field, field)*dx))**0.5

    mechanical_seconds = material_seconds = 0.0
    last_update = None

    def solve_mechanics():
        nonlocal mechanical_seconds
        started = perf_counter()
        residual_value = model.solve(residual_check)
        mechanical_seconds += perf_counter() - started
        return residual_value

    def print_summary(cycle, residual_value):
        print("\nRun summary")
        print(f"  Relative mechanical residual (cycle {cycle}): {residual_value:.3e}")
        if last_update is not None:
            update_cycle, missed = last_update
            print(f"  Theta update (cycle {update_cycle}): {missed:,} of {triangle_count:,} "
                  "triangles missed the local tolerance")
        print(f"  Mechanical solves: {mechanical_seconds:.3f} s")
        if last_update is not None:
            print(f"  Material updates: {material_seconds:.3f} s")
        print(f"Elapsed time: {perf_counter() - start:.2f} s", flush=True)

    # Each history row describes the current pair (mechanics, material).
    with (fd.CheckpointFile(str(output/"solution.h5"), "w") as snapshots,
          (output/"history.csv").open("w", newline="") as stream):
        history = csv.writer(stream)
        history.writerow(("cycle", "stage", "internal_energy", "objective",
                          "relative_residual", "material_kkt", "cells_at_local_limit",
                          "elapsed_seconds"))

        def record(cycle, stage, error=None, kkt=None, limited=None):
            internal = float(fd.assemble(internal_form))
            cost = 0.0 if inclusion else float(fd.assemble(cost_form))
            work = float(fd.assemble(work_form))
            objective = internal - work + cost
            history.writerow((cycle, stage, internal, objective, error, kkt, limited,
                              perf_counter() - start))
            stream.flush()
            if observe is not None:
                observe(cycle, stage, mesh, u, model.ds, work, error, kkt)
            if stage in ("mechanical", "final_mechanical"):
                save_solution(snapshots, model, error, cycle=cycle, stage=stage, theta=theta, options=args)
                if observe_mechanics is not None:
                    observe_mechanics(cycle, stage, model, error, output)
            return objective

        previous_objective = record(0, "initial")
        consecutive = 0
        converged = False
        mechanical_failure = False
        pending_material = False
        check_matrix = None
        if not fixed_cycles and not inclusion:
            previous_state = fd.Function(model.W)
            previous_parts = fd.split(previous_state)
            previous_E = tensor(previous_parts) + strain(previous_parts[3])
            previous_inc = inc(tensor(previous_parts))
        for cycle in range(1, cycles + 1):
            if not fixed_cycles and not inclusion:
                previous_state.assign(state)
            error = solve_mechanics()
            pending_material = False
            export_stage = "mechanical"
            record(cycle, export_stage, error)
            print(f"Cycle {cycle}: mechanical residual {error:.3e}", flush=True)
            mechanical_failure = not error <= RESIDUAL_TOL
            if mechanical_failure or inclusion:
                break

            update_start = perf_counter()
            old_theta = theta.dat.data_ro.copy()
            q_values, inc2_values = cell_values(Q(E)), cell_values(incompatibility**2)
            update = minimize_theta(q_values, inc2_values)
            local_ok = update.converged
            missed = np.count_nonzero(~local_ok)
            last_update = cycle, missed
            allowed = local_ok | (fixed_cycles & (update.status == "iteration_limit"))
            if not np.all(allowed):
                material_seconds += perf_counter() - update_start
                print_summary(cycle, error)
                raise RuntimeError(f"Unresolved material update: {np.unique(update.status[~allowed])}")
            theta.dat.data[:] = update.theta
            pending_material = True
            kkt = material_stationarity(q_values, inc2_values)
            material_seconds += perf_counter() - update_start
            if fixed_cycles:
                record(cycle, "material", kkt=kkt, limited=missed)
                continue

            # Reuse the storage, reassembling the entries with the new theta.
            check_matrix = fd.assemble(model.a, tensor=check_matrix, mat_type="aij")
            updated_residual = residual_check(check_matrix.petscmat, state, model.load)
            objective = record(cycle, "material", updated_residual, kkt)
            theta_change = np.max(abs(update.theta - old_theta)/np.maximum(update.theta, old_theta))
            strain_change = relative(l2(E - previous_E), max(l2(E), l2(previous_E)))
            inc_change = relative(l2(incompatibility - previous_inc),
                                  max(l2(incompatibility), l2(previous_inc)))
            energy_change = relative(abs(objective - previous_objective),
                                     max(abs(objective), abs(previous_objective)))
            previous_objective = objective
            stable = (all(change <= FIELD_CHANGE_TOL
                          for change in (theta_change, strain_change, inc_change))
                      and energy_change <= 1e-7 and updated_residual <= RESIDUAL_TOL
                      and kkt <= KKT_TOL)
            consecutive = consecutive + 1 if stable else 0
            if consecutive == 2:
                error = solve_mechanics()
                pending_material = False
                export_stage = "final_mechanical"
                q_values, inc2_values = cell_values(Q(E)), cell_values(incompatibility**2)
                kkt = material_stationarity(q_values, inc2_values)
                previous_objective = record(cycle, export_stage, error, kkt)
                mechanical_failure = not error <= RESIDUAL_TOL
                if mechanical_failure:
                    break
                # Bound the distance to the material minimizer for the re-solved strain.
                final_minimum = minimize_theta(q_values, inc2_values)
                current_theta = theta.dat.data_ro
                theta_error = abs(final_minimum.theta - current_theta) + final_minimum.error_bound
                converged = (kkt <= KKT_TOL
                             and np.all(final_minimum.converged
                                        & (theta_error <= FIELD_CHANGE_TOL*current_theta)))
                if converged:
                    break
                consecutive = 0

    if pending_material:
        # The paper figures show the last mechanical solve with the theta it used.
        theta.dat.data[:] = old_theta
    # A linear projection of a squared stress can undershoot zero. Display
    # the cell average of the squared stress, evaluated with the saved material.
    sigma2 = fd.Function(DG0, name="sigma_M_squared")
    sigma2.dat.data[:] = fd.assemble(4*mu**2*Q(E)*cell_test*dx).dat.data_ro / cell_area
    degree_one = fd.FunctionSpace(mesh, "DG", 1)
    displacement, multiplier = state.subfunctions[3:]
    displacement.rename("displacement")
    multiplier.rename("auxiliary_multiplier")
    fields = [displacement, multiplier,
              fd.project(incompatibility, degree_one, name="incompatibility"),
              sigma2,
              fd.Function(DG0, name="mu").interpolate(mu)]
    if inclusion:
        inverse_d = fd.Function(DG0, name="inverse_d").interpolate(1/d)
        inclusion_region = fd.Function(DG0, name="inclusion_region")
        inclusion_region.dat.data[:] = mask
        fields.extend((inverse_d, inclusion_region))
    else:
        fields.append(theta)
    VTKFile(str(output/"fields.pvd")).write(*fields, time=float(cycle))
    print(f"Saved all mechanical solves to solution.h5 and {export_stage} cycle {cycle} to fields.pvd")
    if inclusion:
        ux_max = np.max(abs(displacement.dat.data_ro[:, 0]))
        scale = 0.1/ux_max if ux_max else 0.0
    else:
        scale = PAPER_DISPLAY_SCALE[args.problem]
    print(f"ParaView Warp By Vector: displacement, paper display scale {scale:.5g}")
    print_summary(cycle, error)
    if mechanical_failure:
        raise SystemExit(f"Mechanical residual {error:.3e} failed the {RESIDUAL_TOL:.0e} target. "
                         "The exported fields are diagnostic.")
    if inclusion:
        print("Completed the fixed-material solve.")
    elif fixed_cycles:
        print(f"Completed {cycle} fixed cycles.")
    elif converged:
        print(f"Converged after {cycle} cycles.")
    else:
        raise SystemExit(f"Cycle cap reached after {cycle} cycles without convergence.")


if __name__ == "__main__":
    main()
