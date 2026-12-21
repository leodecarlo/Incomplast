"""Generate a tagged traction-plate mesh with Netgen."""

import argparse
import math
from pathlib import Path
import sys

if __package__:
    from . import refine
else:
    import refine


def make_mesh(maxh, global_levels=0):
    import firedrake as fd
    from netgen.geom2d import SplineGeometry
    from pyngcore import SetNumThreads

    if fd.COMM_WORLD.size != 1:
        raise ValueError("Run mesh generation with one MPI rank")
    SetNumThreads(1)

    seed_path = Path(__file__).resolve().with_name("traction-237.msh")
    seed = refine.load_mesh(seed_path, 1.0)
    points, cells = refine.mesh_arrays(seed)
    hole_nodes = {node for tag, ends in refine.tagged_edges(seed, cells) if tag == 5 for node in ends}
    hole = sorted(points[list(hole_nodes)], key=lambda xy: math.atan2(xy[1] - .5, xy[0] - .5))

    geometry = SplineGeometry()
    geometry.AddRectangle((0, 0), (1, 1), bcs=[4, 2, 3, 1], leftdomain=1, rightdomain=0)
    # The hole points run counterclockwise, so the plate is on their right.
    rim = [geometry.AppendPoint(*xy) for xy in hole]
    for first, last in zip(rim, rim[1:] + rim[:1], strict=True):
        geometry.Append(["line", first, last], bc=5, leftdomain=0, rightdomain=1)

    mesh = refine.label_exterior(fd.Mesh(geometry.GenerateMesh(maxh=maxh, grading=.3)), 1.0)
    initial_cells = mesh.num_cells()
    if global_levels:
        mesh = refine.label_exterior(fd.MeshHierarchy(mesh, global_levels)[-1], 1.0)
    if set(mesh.exterior_facets.unique_markers) != {1, 2, 3, 4, 5}:
        raise ValueError("Expected the four outer boundaries and the hole")
    return mesh, initial_cells


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--maxh", type=float, default=.06, help="Netgen global mesh size (default: 0.06)")
    parser.add_argument("--global-levels", type=int, default=0, help="Number of global midpoint refinements")
    output_options = parser.add_mutually_exclusive_group()
    output_options.add_argument("--output", type=Path, help="Save to a .msh file with a name you choose")
    output_options.add_argument("--output-dir", type=Path, help="Save as traction-BASE-0.msh in this directory")
    args = parser.parse_args()
    if not math.isfinite(args.maxh) or args.maxh <= 0:
        parser.error("--maxh must be finite and positive")
    if args.global_levels < 0:
        parser.error("--global-levels must be nonnegative")
    if args.output is not None:
        if args.output.suffix != ".msh":
            parser.error("--output must end in .msh")
        if args.output.exists():
            parser.error(f"Choose a new output file. {args.output} already exists")

    # Keep the mesh script's options out of PETSc's command-line parser.
    del sys.argv[1:]
    mesh, initial_cells = make_mesh(args.maxh, args.global_levels)
    print(f"Netgen generated {initial_cells:,} triangles.")
    if args.global_levels:
        print(f"After {args.global_levels} global refinement level(s), the mesh has {mesh.num_cells():,} triangles.")
    if args.output is not None or args.output_dir is not None:
        output = args.output
        if output is None:
            output = args.output_dir / refine.mesh_filename("traction", mesh.num_cells())
        output.parent.mkdir(parents=True, exist_ok=True)
        refine.save_mesh(mesh, output)
        print(f"Saved mesh to {output.resolve()}")


if __name__ == "__main__":
    main()
