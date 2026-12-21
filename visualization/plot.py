"""Render the Incomplast figures from Firedrake PVD output."""

import argparse
from pathlib import Path
import tomllib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import ScalarFormatter
import numpy as np

from plot_plates import deformed_plate, plot_inclusion, plot_traction_or_necking, style_plate
from vtk_fields import boundary_edges, read_datasets, read_vtk, sample_projected_fields


def plot_strain_product(datasets, output):
    """Draw all saved cycles with the same color scale and bounds."""
    snapshots = []
    for cycle, path in datasets:
        grid = read_vtk(path)
        xy, triangles, fields = sample_projected_fields(
            grid, ("displacement", "strain_inner_product"), subdivisions=3
        )
        values = fields["strain_inner_product"][triangles]
        if not np.allclose(values, values[:, :1], rtol=0, atol=1e-16):
            raise ValueError(f"{path}: expected a triangle-average strain product")
        if not snapshots:
            outline = boundary_edges(xy, triangles)
            reference_xy, reference_triangles = xy, triangles
            cell_count = grid.GetNumberOfCells()
        elif not (np.array_equal(xy, reference_xy)
                  and np.array_equal(triangles, reference_triangles)):
            raise ValueError("The strain-product snapshots must use the same mesh")
        plate = deformed_plate(xy, triangles, fields["displacement"])
        snapshots.append((cycle, plate, values[:, 0]))

    low = min(-3e-5, *(values.min() for _, _, values in snapshots))
    high = max(2.4e-4, *(values.max() for _, _, values in snapshots))
    colors = TwoSlopeNorm(vmin=low, vcenter=0, vmax=high)
    all_points = np.concatenate([np.column_stack((plate.x, plate.y)) for _, plate, _ in snapshots])
    lower, upper = all_points.min(axis=0), all_points.max(axis=0)
    pad = .018 * (upper - lower).max()
    bounds = np.column_stack((lower - pad, upper + pad))

    figure, axes = plt.subplots(1, len(snapshots), figsize=(max(8, 11.6 * len(snapshots)/3), 4.65),
                                squeeze=False)
    figure.subplots_adjust(left=.046, right=.9, bottom=.08, top=.75, wspace=.16)
    title = r"Strain product $E_i : \varepsilon(u)$ for traction"
    figure.text(.046, .958, title, fontsize=21, fontweight="bold", color="#182230",
                ha="left", va="top")
    figure.text(.046, .87,
                r"Cell averages of the strain product $E_i : \varepsilon(u)$"
                f"  ·  {cell_count:,} triangles  ·  Deformation scale $s=1$",
                fontsize=10.6, color="#475569", ha="left", va="top")

    for ax, (cycle, plate, values) in zip(axes[0], snapshots, strict=True):
        plot = ax.tripcolor(plate, facecolors=values, shading="flat", cmap="RdBu_r",
                            norm=colors, antialiased=False)
        points = np.column_stack((plate.x, plate.y))
        ax.add_collection(LineCollection(points[outline], linewidths=.48, colors="#455468"))
        style_plate(ax, f"Mechanical cycle {cycle:g}", bounds)

    cax = axes[0, -1].inset_axes([1.034, 0, .05, 1])
    formatter = ScalarFormatter(useMathText=True)
    formatter.set_powerlimits((0, 0))
    bar = figure.colorbar(plot, cax=cax, ticks=[low, low/2, 0, high/2, high], format=formatter)
    bar.ax.tick_params(labelsize=8, length=3)
    bar.outline.set_edgecolor("#c8d0da")
    bar.outline.set_linewidth(.5)
    figure.savefig(output, dpi=185, bbox_inches="tight", pad_inches=.23, facecolor="white",
                   metadata={"Title": "Traction strain product at mechanical cycles "
                             + ", ".join(f"{cycle:g}" for cycle, _, _ in snapshots)})
    plt.close(figure)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figure", choices=("traction", "necking", "inclusion", "strain-product"))
    parser.add_argument("pvd", type=Path, help="fields.pvd or strain-product.pvd from a run")
    parser.add_argument("--output", type=Path, help="PNG path (default: alongside the input)")
    parser.add_argument("--config", type=Path, help="Material settings for an older inclusion export")
    args = parser.parse_args(argv)
    if args.config is not None and args.figure != "inclusion":
        parser.error("--config applies to inclusion plots")
    filename = "traction-strain-product" if args.figure == "strain-product" else args.figure
    output = args.output or args.pvd.with_name(f"{filename}.png")
    if output.suffix.lower() != ".png":
        parser.error("--output must end in .png")
    try:
        datasets = read_datasets(args.pvd)
        output.parent.mkdir(parents=True, exist_ok=True)
        if args.figure == "strain-product":
            plot_strain_product(datasets, output)
        else:
            cycle, path = datasets[-1]
            grid = read_vtk(path)
            if args.figure == "inclusion":
                settings = {}
                if args.config is not None:
                    with args.config.open("rb") as stream:
                        settings = tomllib.load(stream).get("inclusion", {})
                plot_inclusion(cycle, grid, output, settings)
            else:
                plot_traction_or_necking(args.figure, cycle, grid, output)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
