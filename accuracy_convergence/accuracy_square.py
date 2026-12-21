"""Measure strain and incompatibility errors on the unit square with the baseline solver."""

import argparse
from collections import Counter
import csv
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import sys
import traceback

HERE = Path(__file__).resolve().parent
BASELINE = HERE.parent
sys.path[:0] = [str(HERE), str(BASELINE)]

import hct
import manufactured
from accuracy_precision import quad_sources
from hct import Mechanics
from meshes.refine import label_exterior, mesh_arrays, save_mesh, tagged_edges

import firedrake as fd
from firedrake.petsc import PETSc
import numpy as np

MESHES = BASELINE/"meshes/accuracy_reproduction/a"
LEVELS = (2, 4, 8, 16, 32)
ERROR_KEYS = ("strain_l2_error", "incompatibility_l2_error")


def mesh_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verified_mesh(path, n):
    """Check the saved mesh directly, before any relabeling."""
    mesh = fd.Mesh(str(path))
    points, cells = mesh_arrays(mesh)
    grid = np.rint(points*n).astype(int)
    expected_nodes = {(i, j) for i in range(n+1) for j in range(n+1)}
    if (len(points) != len(expected_nodes) or set(map(tuple, grid)) != expected_nodes
            or not np.array_equal(points*n, grid)):
        raise ValueError(f"{path} does not contain the expected square grid")

    # A left diagonal joins the upper-left and lower-right vertices.
    expected = set()
    for i in range(n):
        for j in range(n):
            cross = ((i, j+1), (i+1, j))
            for corner in ((i, j), (i+1, j+1)):
                expected.add(tuple(sorted((*cross, corner))))
    actual = {tuple(sorted(map(tuple, grid[triangle]))) for triangle in cells}
    if mesh.num_cells() != 2*n*n or actual != expected:
        raise ValueError(f"{path} differs from the original left-diagonal triangulation")

    boundary = {1: (0, 0), 2: (0, n), 3: (1, n), 4: (1, 0)}
    counts = Counter()
    for tag, (a, b) in tagged_edges(mesh, cells):
        axis, level = boundary[tag]
        if grid[a, axis] != level or grid[b, axis] != level:
            raise ValueError(f"{path} has a mislabelled edge with tag {tag}")
        counts[tag] += 1
    if counts != {tag: n for tag in boundary}:
        raise ValueError(f"{path} has incorrect boundary edge counts: {counts}")
    lengths = {tag: float(fd.assemble(fd.Constant(1)*fd.ds(tag, domain=mesh)))
               for tag in boundary}
    if not all(math.isclose(length, 1, abs_tol=1e-12) for length in lengths.values()):
        raise ValueError(f"{path} has incorrect tagged boundary lengths: {lengths}")
    return mesh, {"triangles": mesh.num_cells(), "spacing": 1/n, "diagonal": "left",
                  "tagged_edges": dict(counts), "tagged_lengths": lengths,
                  "path": path.relative_to(BASELINE).as_posix(), "sha256": mesh_digest(path)}


def prepare_meshes():
    MESHES.mkdir(parents=True, exist_ok=True)
    for n in LEVELS:
        path = MESHES/f"square-n{n}.msh"
        if not path.exists():
            save_mesh(label_exterior(fd.UnitSquareMesh(n, n, diagonal="left"), 1.0), path)
        _, info = verified_mesh(path, n)
        print(f"Verified {path}  {info['sha256']}", flush=True)


def independent_residual(model, load):
    matrix = fd.assemble(model.a, mat_type="aij")
    rhs = fd.assemble(load)
    # Reassemble independently and check the saved state without a correction.
    return hct.residual(matrix.petscmat, model.state, rhs)


def measure_level(row, n, output):
    path = MESHES/f"square-n{n}.msh"
    mesh, row["mesh"] = verified_mesh(path, n)
    row["checks"]["mesh"] = True
    x, y = fd.SpatialCoordinate(mesh)
    t = int(n > 2)
    exact_e = fd.as_matrix(((y*y, x*y/2), (x*y/2, x*x+t*x**4)))
    exact_i = 3 + 12*t*x*x
    model = Mechanics(mesh, fd.Constant(2.), fd.Constant(3.), 1+x+x*x,
                      quadrature_degree=10, eps_u=1e-6, eps_p=1e-6)
    load = sum(manufactured.load_rows(model, exact_e, t, model.tests))
    model.set_load(load, options_prefix="baseline_square_")

    # Compare against every test basis function before solving.
    manufactured.check_forms(model, exact_e, row)
    probes = (y*y, x*x, x*y, fd.as_vector((x*y, x*x+y*y)), fd.as_vector((x*x+y, y*y+x)))
    integral_w = 11/2 + t*47/5
    expected = [6/5 + 2*integral_w, 6*(1/5+t/7) + 2*integral_w,
                2/3 - 2*integral_w, 5 + t*6/5, 11/12 + t/5]
    measured = [float(fd.assemble(probe)) for probe in manufactured.load_rows(model, exact_e, t, probes)]
    row["load_probes"] = dict(order=manufactured.ROW_NAMES, expected=expected, measured=measured)
    row["checks"]["polynomial_load_probes"] = bool(np.allclose(measured, expected, rtol=2e-11, atol=1e-12))

    row["solver_residual"] = model.solve()
    row["relative_residual"] = independent_residual(model, load)
    ksp = model.solver.snes.getKSP()
    row["ksp_prefix"] = ksp.getOptionsPrefix()
    row["factor_package"] = ksp.getPC().getFactorSolverType()
    row["checks"]["mumps"] = row["factor_package"] == "mumps"
    row["checks"]["mechanical_residual"] = all(
        0 <= row[key] <= hct.RESIDUAL_TOL for key in ("solver_residual", "relative_residual"))

    ei, u, p, total, inc = model.fields()
    independent_dx = manufactured.split_degree12(mesh)
    fields = dict(strain_l2_error=total-exact_e, incompatibility_l2_error=inc-exact_i)
    row.update({name: manufactured.l2(value, model.dx) for name, value in fields.items()})
    row["independent_degree12"] = {name: manufactured.l2(value, independent_dx) for name, value in fields.items()}
    row["checks"]["hct_piece_quadrature"] = all(
        math.isclose(row[key], value, rel_tol=1e-8, abs_tol=1e-12)
        for key, value in row["independent_degree12"].items())
    expected_norms = [179/210 if t else 41/90, 309/5 if t else 9.]
    observed_norms = [float(fd.assemble(fd.inner(exact_e, exact_e)*independent_dx)),
                      float(fd.assemble(exact_i**2*independent_dx))]
    row["exact_norms_squared"] = dict(expected=expected_norms, measured=observed_norms)
    row["checks"]["exact_norms"] = bool(np.allclose(observed_norms, expected_norms, rtol=2e-11, atol=1e-13))
    if n == 2:
        control = {"Ei": manufactured.l2(ei-exact_e, model.dx), "u": manufactured.l2(u, model.dx),
                   "p": manufactured.l2(p, model.dx)}
        row["control_field_errors"] = control
        row["checks"]["quadratic_reproduction"] = max(
            *control.values(), *(row[key] for key in fields)) < 2e-6

    with fd.CheckpointFile(str(output / f"square-n{n}.h5"), "w") as file:
        hct.save_solution(file, model, row["relative_residual"])


def finish_record(row):
    """Preserve the level and the location of invalid diagnostics in strict JSON."""
    nonfinite = {}

    def clean(value, path):
        if isinstance(value, (float, np.floating)) and not math.isfinite(value):
            nonfinite[path] = str(value)
            return None
        if isinstance(value, dict):
            return {key: clean(item, f"{path}.{key}" if path else key) for key, item in value.items()}
        if isinstance(value, (tuple, list)):
            return [clean(item, f"{path}[{i}]") for i, item in enumerate(value)]
        return value

    row = clean(row, "")
    failed = [name for name, passed in row["checks"].items() if not passed]
    reasons = [row["failure"]] if "failure" in row else []
    if failed:
        reasons.append("Failed " + ", ".join(failed))
    if nonfinite:
        row["nonfinite_diagnostics"] = nonfinite
        reasons.append("Nonfinite diagnostics: " + ", ".join(nonfinite))
    if reasons:
        row.update(status="failed", failure=". ".join(reasons))
    else:
        row["status"] = "passed"
    return row


def write_result(directory, result):
    temporary = directory / "results.tmp.json"
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temporary.replace(directory / "results.json")


def run(output, levels):
    output.mkdir(parents=True, exist_ok=False)
    used = [Path(hct.__file__), BASELINE/"material.py", BASELINE/"config.toml", BASELINE/"meshes/refine.py",
            Path(__file__), Path(manufactured.__file__)]
    result = {"status": "running", "settings": {
                  "kappa": 2, "mu": 3, "d": "1+x+x^2", "eps_u": 1e-6, "eps_p": 1e-6,
                  "quadrature_degree": 10, "independent_rule": "3 HCT pieces, 7x7 Gauss-Duffy each",
                  "mechanical_residual_tolerance": hct.RESIDUAL_TOL,
                  "residual_precision": "binary64 with binary128 recheck",
                  "binary128_recheck_range": hct.RESIDUAL_RECHECK},
              "command": sys.argv, "firedrake": version("firedrake"), "petsc": PETSc.Sys.getVersion(),
              "mpi_ranks": fd.COMM_WORLD.size,
              "source_sha256": {**{file.name: mesh_digest(file) for file in used}, **quad_sources()},
              "levels": []}
    write_result(output, result)
    previous = None
    for n in levels:
        row = dict(intervals=n, triangles=2*n*n, h=1/n, checks={})
        try:
            measure_level(row, n, output)
            if previous and previous["intervals"]*2 == n:
                row["checks"]["decreasing_quartic_errors"] = all(
                    row[key] < previous[key] for key in ERROR_KEYS)
                for name in ("strain", "incompatibility"):
                    key = f"{name}_l2_error"
                    row[f"{name}_rate"] = math.log2(previous[key]/row[key])
        except Exception as error:
            row["failure"] = f"{type(error).__name__}: {error}"
            previous = None
            traceback.print_exc()
        row = finish_record(row)
        previous = row if n > 2 and row["status"] == "passed" else None
        result["levels"].append(row)
        write_result(output, result)
        print(f"N={n} {row['status']} E={row.get('strain_l2_error')} I={row.get('incompatibility_l2_error')}", flush=True)
    result["status"] = "passed" if all(row["status"] == "passed" for row in result["levels"]) else "failed"
    write_result(output, result)
    columns = ["intervals", "triangles", "h", "mesh_path", "mesh_sha256", "status",
               "strain_l2_error", "strain_rate", "incompatibility_l2_error", "incompatibility_rate",
               "relative_residual"]
    with (output/"square.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in result["levels"]:
            writer.writerow({**row, "mesh_path": row.get("mesh", {}).get("path"),
                             "mesh_sha256": row.get("mesh", {}).get("sha256")})
    return 0 if result["status"] == "passed" else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-meshes", action="store_true", help="Generate the five mesh inputs if absent")
    parser.add_argument("--levels", nargs="+", type=int, choices=LEVELS, default=LEVELS)
    parser.add_argument("--output-dir", type=Path, help="New directory for results")
    args = parser.parse_args()
    if fd.COMM_WORLD.size != 1:
        parser.error("Use a serial job")
    if not (args.prepare_meshes or args.output_dir):
        parser.error("Supply --prepare-meshes or --output-dir")
    if args.prepare_meshes:
        prepare_meshes()
    if args.output_dir is not None:
        return run(args.output_dir.resolve(), sorted(set(args.levels)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
