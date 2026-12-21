"""Measure the product of the two strain parts in the paper traction case."""

import argparse
import csv
from pathlib import Path

import hct
import firedrake as fd
from firedrake.output import VTKFile
import ufl


CYCLES = (5, 15, 20)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, help="New output directory for this run")
    args = parser.parse_args()
    options = ["--problem", "traction", "--mode", "paper", "--cells", "4644",
               "--sampling", "barycentre", "--material-iterations", "10", "--stopping", "fixed",
               "--cycles", str(CYCLES[-1]), "--hole-levels", "0", "--band-levels", "0",
               "--no-mesh-only"]
    if args.output_dir is not None:
        options.extend(["--output-dir", str(args.output_dir)])

    vtk = None
    measured = []

    def observe(cycle, stage, model, residual, output_dir):
        nonlocal vtk
        if stage != "mechanical" or cycle not in CYCLES or not residual <= hct.RESIDUAL_TOL:
            return

        Ei, u, p, _, _ = model.fields()
        product = fd.inner(Ei, hct.strain(u))
        dx = model.dx

        # The table integrates the product and its square on the reference mesh.
        integral = float(fd.assemble(product * dx))
        stabilization = float(fd.assemble(model.eps_p * fd.inner(p, u) * dx))
        cell_space = fd.FunctionSpace(model.mesh, "DG", 0)
        cell_test = fd.TestFunction(cell_space)
        areas = fd.assemble(cell_test * dx).dat.data_ro.copy()
        rms = (float(fd.assemble(product**2 * dx)) / float(areas.sum())) ** .5

        # Each triangle gets one display value, the average of the product there.
        cell_integrals = fd.assemble(product * cell_test * dx)
        cell_average = fd.Function(cell_space, name="strain_inner_product")
        cell_average.dat.data[:] = cell_integrals.dat.data_ro / areas
        displacement = model.state.subfunctions[3].copy(deepcopy=True)
        displacement.rename("displacement")

        if vtk is None:
            vtk = VTKFile(str(output_dir / "strain-product.pvd"), target_degree=2,
                          target_continuity=ufl.L2)
        vtk.write(cell_average, displacement, time=float(cycle))

        csv_path = output_dir / "strain-product.csv"
        with csv_path.open("a" if measured else "x", newline="") as stream:
            writer = csv.writer(stream)
            if not measured:
                writer.writerow(("cycle", "integral", "local_rms", "stabilization",
                                 "constraint_difference"))
            writer.writerow((cycle, integral, rms, stabilization, integral - stabilization))
        measured.append(cycle)
        print(f"Cycle {cycle} strain product {integral:+.6e}, local RMS {rms:.6e}", flush=True)

    hct.main(options, observe_mechanics=observe)
    if tuple(measured) != CYCLES:
        raise SystemExit(f"Expected measurements at {CYCLES}, saved {tuple(measured)}.")
    print("Saved strain-product.csv and strain-product.pvd in the run directory.")


if __name__ == "__main__":
    main()
