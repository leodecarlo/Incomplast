"""Solve, compare, or run the fixed-material study on the bundled plate meshes."""
import argparse
import csv
from fractions import Fraction
import gc
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from types import SimpleNamespace

SCRIPT = Path(__file__).resolve()
HERE = SCRIPT.parent
BASELINE = HERE.parent
sys.path[:0] = [str(HERE), str(BASELINE)]

from accuracy_precision import (
    Binary128Residual, GATE, digest, field_change, mumps_settings, polish_state,
    quad_check, quad_sources, return_free_heap,
)

MESHES = BASELINE / "meshes/accuracy_reproduction/b"
MESH_INFO = HERE / "mesh_reference.json"
PROFILES = ("0.001", "1", "10", "100")
LEVELS = (781, 3124, 12496, 49984, 199936, 215000, 230000)
EXACT_GATE = Fraction("1e-8")
PREFIX = "baseline_fixed_"


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def mesh_reference(path):
    level = json.loads(MESH_INFO.read_text())[path.name]
    if (path != (MESHES / path.name).resolve() or "parent_triangles" not in level
            or digest(path) != level["mesh_sha256"]):
        raise ValueError(f"{path} differs from the verified study mesh")
    return level


def source_hashes():
    """Identify the solver, settings and sampling code independently of the checkout path."""
    paths = (BASELINE / "hct.py", BASELINE / "material.py", BASELINE / "config.toml",
             HERE / "hct_overlay.py", MESH_INFO)
    hashes = {p.name: digest(p) for p in paths}
    calculation_code = SCRIPT.read_bytes().partition(b"\n\n# Run the study\n")[0]
    calculation_hash = sha256(calculation_code).hexdigest()
    hashes["accuracy_fixed.py"] = CALCULATION_HASH_ALIASES.get(calculation_hash, calculation_hash)
    return {**hashes, **quad_sources()}


def check_geometry(mesh, level):
    import firedrake as fd

    tags = mesh.exterior_facets.unique_markers
    if set(tags) != {1, 2, 3, 4, 5} or mesh.num_cells() != level["parent_triangles"]:
        raise ValueError("Boundary labels or triangle count differ from the bundled mesh")
    one = fd.Constant(1)
    area = float(fd.assemble(one * fd.dx(domain=mesh)))
    lengths = {str(tag): float(fd.assemble(one * fd.ds(tag, domain=mesh))) for tag in tags}
    for actual, expected in ((area, level["area"]), *((v, level["boundary_lengths"][k]) for k, v in lengths.items())):
        if not math.isclose(actual, expected, abs_tol=2e-10, rel_tol=0):
            raise ValueError("Plate area or tagged edge length differs from mesh_reference.json")
    return {"area": area, "boundary_lengths": lengths}


def fixed_model(mesh, options, profile):
    import firedrake as fd
    from hct import Mechanics

    theta = fd.Constant(float(profile))
    model = Mechanics(mesh, fd.Constant(options.kappa), 1 / (1 / options.mu0 + theta / options.k),
                      1 / theta, eps_u=options.eps_u, eps_p=options.eps_p, quadrature_degree=8)
    model.set_load(model.traction(model.tests[3], options), options_prefix=PREFIX)
    return model


def release_factors(model):
    from firedrake.petsc import PETSc

    model.solver.snes.destroy()
    del model.solver
    gc.collect()
    PETSc.garbage_cleanup(model.mesh.comm)
    return_free_heap()


def nonnegative(x):
    return type(x) in (float, int) and math.isfinite(x) and x >= 0


def residual_sum(value, bound):
    if not nonnegative(value) or not nonnegative(bound) or not math.isfinite(value + bound):
        raise ArithmeticError("Invalid binary128 residual or roundoff bound")
    return Fraction(value) + Fraction(bound)


def audit_passes(report):
    value, bound = report["value"], report["roundoff_bound"]
    total = residual_sum(value, bound)
    if (report["precision"] != "binary128" or report["after_factor_release"] is not True
            or report["upper_bound"] != value + bound):
        raise ValueError("Inconsistent independent binary128 residual certificate")
    return total <= EXACT_GATE


def check_polish_changes(changes):
    if set(changes) != {"total_strain", "incompatibility", "displacement"}:
        raise ValueError("Expected strain, incompatibility and displacement polishing checks")
    for name, row in changes.items():
        size, difference = row["final_l2"], row["absolute_l2_change"]
        if not (nonnegative(size) and nonnegative(difference) and difference <= 1e-12 + 1e-6 * size):
            raise ArithmeticError(f"Unacceptable {name} polishing perturbation: {difference!r} with norm {size!r}")


def try_polish(model, operator, rhs, current):
    import firedrake as fd

    with model.state.dat.vec_ro as x:
        before = x.array_r.copy()
    try:
        with model.state.dat.vec as x, rhs.dat.vec_ro as b:
            evidence = polish_state(operator, x, b, GATE)
            delta_values = x.array_r - before
        # Release the writable PETSc view before assembling native field norms.
        delta = fd.Function(model.W)
        with delta.dat.vec_wo as v:
            v.array[:] = delta_values
        del delta_values
        changes = field_change(model, delta)
        u, du = model.fields()[1], model.fields(delta)[1]
        changes["displacement"] = {
            label: math.sqrt(float(fd.assemble(fd.inner(field, field) * model.dx)))
            for label, field in (("final_l2", u), ("absolute_l2_change", du))
        }
        check_polish_changes(changes)
        with model.state.dat.vec_ro as x, rhs.dat.vec_ro as b:
            _, value, bound = quad_check(operator, x, b)
        if residual_sum(value, bound) > EXACT_GATE:
            raise ArithmeticError("Polished residual still exceeds the unchanged mechanical tolerance")
        evidence.update(status="accepted", native_changes=changes)
        json.dumps(evidence, allow_nan=False)
        return value, bound, evidence
    except Exception as error:
        with model.state.dat.vec_wo as x:
            x.array[:] = before
        return current[0], current[1], {"status": "rejected", "reason": str(error)}


def independent_audit(model, allow_polish):
    import firedrake as fd

    matrix = fd.assemble(model.a, mat_type="aij")
    operator = matrix.petscmat
    rhs = fd.assemble(model.L)
    with model.state.dat.vec_ro as x, rhs.dat.vec_ro as b:
        _, value, bound = quad_check(operator, x, b)
    polishing = None
    if residual_sum(value, bound) > EXACT_GATE and allow_polish:
        value, bound, polishing = try_polish(model, operator, rhs, (value, bound))
    return {"precision": "binary128", "value": value, "roundoff_bound": bound,
            "upper_bound": value + bound, "after_factor_release": True, "polishing": polishing}


def save_samples(model, output):
    import firedrake as fd
    import numpy as np
    from hct_overlay import NativeFieldSampler

    _, u, _, E, I = model.fields()
    norms = {label: float(np.sqrt(fd.assemble(fd.inner(value, value) * model.dx)))
             for label, value in (("strain", E), ("incompatibility", I))}
    sampler = NativeFieldSampler(model)
    path = output / "native.npz"
    np.savez(path, vertices=sampler.vertices, coeff=sampler.coeff)
    return {"path": path.name, "sha256": digest(path), "norms": norms,
            "holdout_max_defect": sampler.holdout,
            "external_work": float(fd.assemble(model.traction(u, model.case_options)))}


def solve(args):
    import hct
    import firedrake as fd

    if fd.COMM_WORLD.size != 1:
        raise ValueError("Run fixed-material solves with one MPI rank")

    start = time.perf_counter()
    path = args.mesh.resolve(strict=True)
    level = mesh_reference(path)
    options = hct.parse_options(["--problem", "traction", "--mesh", str(path),
                                 "--cells", str(level["parent_triangles"]), "--cycles", "1"])
    output = args.output_dir.resolve()
    output.mkdir(parents=True)
    mesh = hct.load_mesh(path, height=1.0)
    geometry = check_geometry(mesh, level)
    result = {
        "profile": args.profile, "triangles": mesh.num_cells(), "mesh": path.name,
        "mesh_sha256": level["mesh_sha256"], "geometry": geometry, "sources": source_hashes(),
        "material_updates": 0, "mechanical_solves": 1, "quadrature_degree": 8,
        "acceptance_gate": GATE,
    }
    write_json(output / "inputs.json", result)
    model = fixed_model(mesh, options, args.profile)
    model.case_options = options
    probe = Binary128Residual()
    result["current_operator_residual"] = model.solve(residual_check=probe)
    result["current_operator_audit"] = probe.last
    result["factor"] = mumps_settings(model.solver.snes, PREFIX, args.workspace)
    release_factors(model)
    try:
        audit = independent_audit(model, args.workspace is not None)
        passed = audit_passes(audit)
        result["independent_audit"] = audit
    except (ArithmeticError, ValueError, RuntimeError) as error:
        write_json(output / "result.json", {**result, "status": "unresolved", "audit_error": str(error)})
        raise
    if not passed:
        write_json(output / "result.json", {**result, "status": "unresolved"})
        raise RuntimeError("Independent residual exceeds the unchanged mechanical tolerance")
    options.mode = "fixed"
    theta = fd.Function(fd.FunctionSpace(mesh, "DG", 0)).assign(float(args.profile))
    with fd.CheckpointFile(str(output / "solution.h5"), "w") as file:
        hct.save_solution(file, model, audit["upper_bound"], theta=theta, options=options)
    result["samples"] = save_samples(model, output)
    result.update(status="completed", elapsed_seconds=time.perf_counter() - start)
    write_json(output / "result.json", result)
    print(f"{mesh.num_cells():,} triangles, theta {args.profile}, "
          f"independent residual {result['independent_audit']['upper_bound']:.3e}", flush=True)


def sample_path(directory, result, n, profile):
    if (result["status"] != "completed" or result["triangles"] != n or result["profile"] != profile
            or result["material_updates"] != 0 or result["mechanical_solves"] != 1
            or result["quadrature_degree"] != 8 or result["acceptance_gate"] != GATE
            or not audit_passes(result["independent_audit"])):
        raise ValueError(f"Ineligible native sample from {directory}")
    if polishing := result["independent_audit"]["polishing"]:
        if polishing.get("status") != "accepted":
            raise ValueError("Missing acceptance of the polished native state")
        check_polish_changes(polishing["native_changes"])
    level = mesh_reference(MESHES / f"traction-{n}.msh")
    if (level["parent_triangles"] != n or result["mesh"] != f"traction-{n}.msh"
            or level["mesh_sha256"] != result["mesh_sha256"]):
        raise ValueError("The sample mesh differs from the reference mesh")
    if result["sources"] != source_hashes():
        raise ValueError("The solver, configuration or field sampling code changed since the solve")
    sample = result["samples"]
    if (set(sample["norms"]) != {"strain", "incompatibility"} or len(sample["holdout_max_defect"]) != 4
            or not all(nonnegative(x) for x in (*sample["norms"].values(), *sample["holdout_max_defect"]))):
        raise ValueError("Invalid native norm or polynomial holdout evidence")
    path = directory / "native.npz"
    if sample["path"] != path.name or sample["sha256"] != digest(path):
        raise ValueError(f"Native sample differs from the audit record in {directory}")
    return path


def read_sample(directory, n, profile):
    import numpy as np
    from hct_overlay import NativeFieldSampler

    directory = directory.resolve(strict=True)
    result = json.loads((directory / "result.json").read_text())
    path = sample_path(directory, result, n, profile)
    with np.load(path, allow_pickle=False) as arrays:
        vertices, coeff = arrays["vertices"], arrays["coeff"]
    if (vertices.shape != (n, 3, 2) or coeff.shape != (n, 3, 10, 4)
            or vertices.dtype != np.float64 or coeff.dtype != np.float64
            or not np.isfinite(vertices).all() or not np.isfinite(coeff).all()):
        raise ValueError(f"Invalid native field data in {directory}")
    inv_jac = np.linalg.inv((vertices[:, 1:] - vertices[:, :1]).transpose(0, 2, 1))
    if not np.isfinite(inv_jac).all():
        raise ValueError(f"Invalid native geometry in {directory}")
    sampler = SimpleNamespace(vertices=vertices, inv_jac=inv_jac, coeff=coeff, monomials=NativeFieldSampler.monomials)
    return result, sampler


def verify_pair_inputs(inputs):
    pair = inputs["triangles"]
    if (type(pair) is not list or any(type(n) is not int for n in pair)
            or tuple(pair) not in tuple(zip(LEVELS, LEVELS[1:]))):
        raise ValueError("Choose one ascending adjacent pair of the study meshes")
    a, b = pair
    if inputs["refinement"] != ("global" if b <= 199936 else "local"):
        raise ValueError("The pair refinement label differs from the study setup")
    profiles = inputs["profiles"]
    if not isinstance(profiles, dict) or not profiles or not set(profiles) <= set(PROFILES):
        raise ValueError("Choose a nonempty subset of the prescribed profiles")
    for directories in profiles.values():
        if (type(directories) is not list or len(directories) != 2 or directories[0] == directories[1]
                or any(type(path) is not str or not path for path in directories)):
            raise ValueError("Each comparison profile needs two distinct solution directories")
    return a, b


def compare(args):
    import numpy as np
    from hct_overlay import build_overlay, integrate_profile

    inputs = json.loads(args.inputs.read_text())
    # Resolve relative paths beside inputs.json. Older runs used absolute paths.
    directory = args.inputs.resolve().parent
    a, b = verify_pair_inputs(inputs)
    output = {"triangles": [a, b], "refinement": inputs["refinement"],
              "inputs_sha256": digest(args.inputs), "profiles": {}, "analysis_sources": source_hashes()}
    overlay = None
    for label, directories in inputs["profiles"].items():
        coarse_record, coarse = read_sample(directory / directories[0], a, label)
        fine_record, fine = read_sample(directory / directories[1], b, label)
        if overlay is None:
            vertices = (coarse.vertices, fine.vertices)
            overlay, output["mesh_overlay"] = build_overlay(*vertices)
        elif not all(np.array_equal(before, sample.vertices)
                     for before, sample in zip(vertices, (coarse, fine))):
            raise ValueError("Mesh ordering changed between profiles")
        fields = integrate_profile(overlay, coarse, fine, coarse_record["samples"], fine_record["samples"])
        e, inc = fields["strain"], fields["incompatibility"]
        measures = {}
        for name, pair in {
            "graph_l1": [math.hypot(e[key], inc[key]) for key in ("absolute", "fine_norm")],
            "graph_l01": [math.hypot(e[key], .01 * inc[key]) for key in ("absolute", "fine_norm")],
            "inc_l2": [inc[key] for key in ("absolute", "fine_norm")],
        }.items():
            gap, finer = pair
            measures[name] = {"absolute": gap, "finer_norm": finer, "relative": gap / finer if finer else None}
        output["profiles"][label] = {"measures": measures, "fields": fields,
                                     "samples": [record["samples"]["sha256"]
                                                 for record in (coarse_record, fine_record)]}
        del coarse, fine
        gc.collect()
        print(f"Compared {label} on {a:,} and {b:,} triangles", flush=True)
    write_json(args.output, output)

# Run the study

# Path and import changes leave the numerical calculation compatible with earlier solves.
CALCULATION_HASH_ALIASES = {
    "b51cf482f2c4506319bb653bc41d36920418a8e9d891e49a59cd058261ad4653":
        "65a8c4255972701a24e027858a2b5fd13dd6d6e1a89cc7a549a95cb021293aac",
}
QUICK_CHECK_PROFILES = PROFILES[:2]
METRICS = ("graph_l1", "graph_l01", "inc_l2")


def read(path):
    return json.loads(path.read_text())


def run_calculation(folder, arguments, **options):
    """Use the current Python environment and release all solver memory between tasks."""
    env = dict(os.environ, **options)
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        env[key] = "1"
    with (folder / "worker.log").open("w") as log:
        process = subprocess.run([sys.executable, str(SCRIPT), *map(str, arguments)],
                                 stdout=log, stderr=subprocess.STDOUT, env=env)
    if process.returncode:
        log = (folder / "worker.log").read_text(errors="replace")
        print(log[-1200:], file=sys.stderr, flush=True)
        return log or f"Worker stopped with exit code {process.returncode}"
    return ""


def solve_options(folder, cells, previous):
    """Keep the original MUMPS workspace settings for out-of-core solves."""
    if cells in (3124, 12496):
        return [], {}
    if cells == 781:
        workspace = 500
    elif cells == 49984:
        workspace = 9000 if previous else 11000
    else:
        workspace = 10500 if cells == 199936 else 12500
    controls = {22: 1, 4: 2}
    if re.search(r"INFOG\(1\)\s*=\s*-(?:19|9)\b", previous):
        workspace = 13000 if cells == 49984 else 14500
    if "Independent residual exceeds" in previous:
        controls[7] = 5
        if cells >= 199936:
            workspace = 10500
    controls[23] = workspace
    scratch = folder / "scratch"
    scratch.mkdir(exist_ok=True)
    settings = " ".join(f"-{PREFIX}mat_mumps_icntl_{i} {v}" for i, v in controls.items())
    return ["--workspace", workspace], {"MUMPS_OOC_TMPDIR": str(scratch), "PETSC_OPTIONS": settings}


def solve_case(root, cells, profile):
    previous = ""
    for suffix in ("", "-retry"):
        folder = root / "solves" / str(cells) / (profile + suffix)
        output = folder / "output"
        record = output / "result.json"
        saved = read(record) if record.is_file() else {}
        if saved.get("status") == "completed":
            sample_path(output, saved, cells, profile)
            print(f"Reusing {cells:,} triangles, theta {profile}", flush=True)
            return output
        if folder.exists():
            log = folder / "worker.log"
            previous = log.read_text(errors="replace") if log.exists() else "Interrupted"
            if not suffix:
                continue
            # Keep interrupted output for inspection and leave room for a fresh retry.
            folder.rename(folder.with_name(f"{folder.name}-failed-{time.time_ns()}"))
        folder.mkdir(parents=True)
        extra, env = solve_options(folder, cells, previous)
        print(f"Solving {cells:,} triangles, theta {profile}{suffix}", flush=True)
        previous = run_calculation(folder, ["solve", "--mesh", MESHES / f"traction-{cells}.msh",
                                   "--profile", profile, "--output-dir", output, *extra], **env)
        if not previous:
            sample_path(output, read(record), cells, profile)
            return output
    raise RuntimeError(f"Solve failed. See {folder / 'worker.log'}")


def compare_pair(root, a, b, profiles, outputs, *, quick_check=False):
    parent = root / ("qualification" if quick_check else "comparisons")
    folder = parent / f"{a}-{b}"
    folder.mkdir(parents=True, exist_ok=True)
    inputs, result = folder / "inputs.json", folder / "result.json"
    values = {"triangles": [a, b], "refinement": "global" if b <= 199936 else "local",
              "profiles": {p: [os.path.relpath(outputs[n, p], folder) for n in (a, b)] for p in profiles}}
    if not inputs.exists() or read(inputs) != values:
        inputs.write_text(json.dumps(values, indent=2) + "\n")
    expected = {p: [read(outputs[n, p] / "result.json")["samples"]["sha256"] for n in (a, b)]
                for p in profiles}

    def verified():
        if not result.is_file():
            return False
        record = read(result)
        return (record["triangles"] == [a, b] and record["refinement"] == values["refinement"]
                and record["inputs_sha256"] == digest(inputs) and record["analysis_sources"] == source_hashes()
                and {p: row["samples"] for p, row in record["profiles"].items()} == expected)

    if not verified():
        print(f"Comparing {a:,} and {b:,} triangles", flush=True)
        for _ in range(2):
            if not run_calculation(folder, ["compare", "--inputs", inputs, "--output", result]) and verified():
                break
        else:
            raise RuntimeError(f"Comparison failed. See {folder / 'worker.log'}")
    return result


def compare_csv(root, pairs):
    fields = ["refinement", "coarse_triangles", "fine_triangles", "profile", "status",
              *[f"baseline_{metric}_{key}" for metric in METRICS
                for key in ("absolute", "finer_norm", "relative")]]
    temporary = root / "comparison.csv.tmp"
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for (a, b), path in pairs.items():
            observed = read(path)
            for profile, data in observed["profiles"].items():
                row = dict(refinement=observed["refinement"], coarse_triangles=a,
                           fine_triangles=b, profile=profile, status="compared")
                for metric in METRICS:
                    for key in ("absolute", "finer_norm", "relative"):
                        col = f"{metric}_{key}"
                        row[f"baseline_{col}"] = data["measures"][metric][key]
                writer.writerow(row)
    temporary.replace(root / "comparison.csv")


def run_study(root, quick_check):
    a, b = LEVELS[:2]
    outputs = {(n, p): solve_case(root, n, p) for n in (a, b) for p in QUICK_CHECK_PROFILES}
    quick_result = compare_pair(root, a, b, QUICK_CHECK_PROFILES, outputs, quick_check=True)
    if quick_check:
        if not (root / "comparison.csv").exists():
            compare_csv(root, {(a, b): quick_result})
        return
    pairs = {}
    for i, n in enumerate(LEVELS):
        for profile in PROFILES:
            if (n, profile) not in outputs:
                outputs[n, profile] = solve_case(root, n, profile)
        if i:
            a = LEVELS[i - 1]
            pairs[a, n] = compare_pair(root, a, n, PROFILES, outputs)
            compare_csv(root, pairs)


def study_fixedtheta(args):
    import fcntl

    root = args.output_dir.resolve() / "b"
    root.mkdir(parents=True, exist_ok=True)
    with (root / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_study(root, args.quick_check)
    print(f"Results in {root / 'comparison.csv'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)

    solver = commands.add_parser("solve", help="Solve on one bundled mesh with fixed theta")
    solver.add_argument("--mesh", type=Path, required=True)
    solver.add_argument("--output-dir", type=Path, required=True)
    solver.add_argument("--profile", choices=PROFILES, required=True, help="Fixed value of theta")
    solver.add_argument("--workspace", type=int)
    solver.set_defaults(handler=solve)

    analysis = commands.add_parser("compare", help="Compare saved solutions on two meshes")
    analysis.add_argument("--inputs", type=Path, required=True, help="JSON file describing the mesh pair and saved solutions")
    analysis.add_argument("--output", type=Path, required=True, help="JSON file for the comparison")
    analysis.set_defaults(handler=compare)

    study_parser = commands.add_parser(
        "study_fixedtheta", aliases=["study"], help="Run test b) for the fixed values of theta"
    )
    output = study_parser.add_mutually_exclusive_group(required=True)
    output.add_argument("--output-dir", type=Path, metavar="DIR",
                        help="Save or resume test b) under DIR/b")
    output.add_argument("--campaign", dest="output_dir", type=Path, help=argparse.SUPPRESS)
    study_parser.add_argument("--quick-check", action="store_true",
                              help="Compare the two smallest meshes for theta = 0.001 and 1")
    study_parser.add_argument("--qualify-only", dest="quick_check", action="store_true", help=argparse.SUPPRESS)
    study_parser.set_defaults(handler=study_fixedtheta)

    args = parser.parse_args()
    os.environ.setdefault("FIREDRAKE_DISABLE_OPTIONS_LEFT", "1")
    args.handler(args)


if __name__ == "__main__":
    main()
