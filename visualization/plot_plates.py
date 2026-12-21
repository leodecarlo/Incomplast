"""Render the deformation and fields for the three plate examples."""

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, Normalize, TwoSlopeNorm
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import FuncFormatter
from matplotlib.tri import Triangulation
import numpy as np

from vtk_fields import boundary_edges, cell_values, sample_projected_fields


THETA_COLORS = LinearSegmentedColormap.from_list(
    "theta", ["#7bd0d9", "#6aaeda", "#7981c6", "#9561b1", "#ae2e94"]
)
INC_COLORS = LinearSegmentedColormap.from_list(
    "incompatibility",
    [(0, "#194489"), (.25, "#629dca"), (.5, "#edf1f3"), (.7, "#f2b274"),
     (.9, "#cb352e"), (1, "#910c23")],
)


def deformed_plate(coordinates, triangles, displacement):
    points = coordinates + displacement
    a = points[triangles[:, 1]] - points[triangles[:, 0]]
    b = points[triangles[:, 2]] - points[triangles[:, 0]]
    if np.any(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0] <= 0):
        raise ValueError("The deformation at scale 1 folds or collapses a displayed triangle")
    return Triangulation(*points.T, triangles)


def full_bounds(points):
    lower, upper = points.min(axis=0), points.max(axis=0)
    padding = .018 * (upper - lower).max()
    return np.column_stack((lower - padding, upper + padding))


def style_plate(ax, title, bounds, background="#e8ebef"):
    ax.set_title(title, fontsize=11, loc="left", pad=6, color="#182230")
    ax.set_xlim(bounds[0])
    ax.set_ylim(bounds[1])
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_facecolor(background)
    for spine in ax.spines.values():
        spine.set_color("#dce2e9")


def add_colorbar(figure, ax, plot, ticks, fmt):
    cax = ax.inset_axes([1.028, 0, .043, 1])
    bar = figure.colorbar(plot, cax=cax, ticks=ticks, format=fmt)
    bar.ax.tick_params(labelsize=8, length=3)
    bar.outline.set_edgecolor("#c8d0da")
    bar.outline.set_linewidth(.5)


def format_tick(value, _position):
    return f"{value:,.0f}" if abs(value) >= 1_000 else f"{value:.3g}"


def plot_traction_or_necking(case, cycle, grid, output):
    """Draw cellwise theta and signed incompatibility on the deformed plate."""
    coordinates, triangles, fields = sample_projected_fields(
        grid, ("displacement",), subdivisions=1
    )
    plate = deformed_plate(coordinates, triangles, fields["displacement"])
    points = np.column_stack((plate.x, plate.y))
    outline = points[boundary_edges(coordinates, triangles)]
    theta = cell_values(grid, "theta")
    inc = cell_values(grid, "incompatibility")
    theta_min, theta_max = float(theta.min()), float(theta.max())
    inc_min, inc_max = float(inc.min()), float(inc.max())
    theta_norm = Normalize(theta_min, theta_max)
    theta_ticks = np.linspace(theta_min, theta_max, 5) if theta_min < theta_max else [theta_min]
    if inc_min < 0 < inc_max:
        inc_norm = TwoSlopeNorm(vmin=inc_min, vcenter=0, vmax=inc_max)
        inc_ticks = [inc_min, inc_min / 2, 0, inc_max / 2, inc_max]
    else:
        limit = max(abs(inc_min), abs(inc_max)) or 1.0
        inc_norm = Normalize(-limit, limit)
        inc_ticks = np.linspace(-limit, limit, 5) if inc_min or inc_max else [0]
    panels = (
        (theta, r"Material parameter $\theta$", THETA_COLORS, theta_norm, theta_ticks),
        (inc, r"Signed incompatibility $\operatorname{inc}E$", INC_COLORS, inc_norm, inc_ticks),
    )

    title = {"traction": "Uniaxial traction", "necking": "Necking"}[case]
    figure, axes = plt.subplots(1, 2, figsize=(9.4, 3.9 if case == "necking" else 5.2))
    figure.subplots_adjust(left=.055, right=.865, bottom=.055, top=.775, wspace=.32)
    figure.text(.055, .96, title, fontsize=21, fontweight="bold", color="#182230", va="top")
    figure.text(
        .055, .871,
        f"Mechanical cycle {cycle:g}  ·  {grid.GetNumberOfCells():,} triangles  ·  Deformation scale $s=1$",
        fontsize=10.6, color="#475569", va="top",
    )
    bounds = full_bounds(points)
    for ax, (values, label, colors, norm, ticks) in zip(axes, panels, strict=True):
        plot = ax.tripcolor(plate, facecolors=values, shading="flat",
                            cmap=colors, norm=norm, antialiased=False)
        ax.add_collection(LineCollection(outline, linewidths=.38, colors="#455468"))
        style_plate(ax, label, bounds)
        add_colorbar(figure, ax, plot, ticks, FuncFormatter(format_tick))
    figure.savefig(output, dpi=185, facecolor="white", bbox_inches="tight", pad_inches=.23)
    plt.close(figure)


def has_field(grid, name):
    return grid.GetPointData().HasArray(name) or grid.GetCellData().HasArray(name)


def inclusion_material(fields, settings):
    """Read the real material regions and coefficients, with a fallback for older exports."""
    mu = fields["mu"]
    if "inclusion_region" in fields:
        region = fields["inclusion_region"]
        inside = region > .5
        if not np.allclose(region, inside, atol=1e-10, rtol=0):
            raise ValueError("The saved inclusion_region field must be 0 in the matrix and 1 inside")
    else:
        if not {"mu_inside", "mu_outside"} <= settings.keys():
            raise ValueError("Older inclusion exports need the original material settings from config.toml")
        inside = np.isclose(mu, settings["mu_inside"], rtol=1e-10, atol=0)
        outside = np.isclose(mu, settings["mu_outside"], rtol=1e-10, atol=0)
        if not np.all(inside ^ outside):
            raise ValueError("The saved shear modulus does not distinguish the configured material regions")
    if not inside.any() or inside.all():
        raise ValueError("The inclusion figure needs cells from both material regions")

    mu_by_region = (float(mu[inside][0]), float(mu[~inside][0]))
    if "inverse_d" in fields:
        inverse_d = fields["inverse_d"]
        if np.any(inverse_d <= 0):
            raise ValueError("The saved inverse_d field must be positive")
        d_by_region = tuple(1 / float(inverse_d[mask][0]) for mask in (inside, ~inside))
        if any(not np.allclose(inverse_d[mask], 1 / d, rtol=1e-10, atol=0)
               for mask, d in zip((inside, ~inside), d_by_region, strict=True)):
            raise ValueError("The inclusion figure expects a constant inverse_d in each material region")
    else:
        if not {"d_inside", "d_outside"} <= settings.keys():
            raise ValueError("Older inclusion exports need the original d_inside and d_outside")
        d_by_region = (settings["d_inside"], settings["d_outside"])
        if any(not np.isfinite(d) or d <= 0 for d in d_by_region):
            raise ValueError("The configured d_inside and d_outside must be finite and positive")
    if any(not np.allclose(mu[mask], coefficient, rtol=1e-10, atol=0)
           for mask, coefficient in zip((inside, ~inside), mu_by_region, strict=True)):
        raise ValueError("The inclusion figure expects a constant shear modulus in each material region")
    return inside, mu_by_region, d_by_region


def plot_inclusion(cycle, grid, output, settings):
    """Draw the material coefficient, signed incompatibility and matrix close-up."""
    required = ("displacement", "mu", "incompatibility")
    required += tuple(name for name in ("inclusion_region", "inverse_d") if has_field(grid, name))
    coordinates, triangles, fields = sample_projected_fields(grid, required, subdivisions=4)
    inside, (mu_inside, mu_outside), (d_inside, d_outside) = inclusion_material(fields, settings)
    if not np.all(inside[triangles] == inside[triangles[:, :1]]):
        raise ValueError("Expected a mesh fitted to the inclusion boundary")
    inside_triangle = inside[triangles[:, 0]]

    plate = deformed_plate(coordinates, triangles, fields["displacement"])
    matrix = Triangulation(plate.x, plate.y, triangles, mask=inside_triangle)
    points = np.column_stack((plate.x, plate.y))
    outline = points[boundary_edges(coordinates, triangles)]
    interface = points[boundary_edges(coordinates, triangles[inside_triangle])]
    inclusion_points = points[inside]
    lower, upper = inclusion_points.min(axis=0), inclusion_points.max(axis=0)
    centre = (lower + upper) / 2
    half_width = .78 * (upper - lower).max()
    zoom = np.column_stack((centre - half_width, centre + half_width))

    figure, axes = plt.subplots(1, 3, figsize=(12.5, 5.25))
    figure.subplots_adjust(left=.046, right=.903, bottom=.105, top=.74, wspace=.34)
    figure.text(.046, .965, "Inclusion", fontsize=21, fontweight="bold", color="#182230", va="top")
    figure.text(
        .046, .878,
        f"Fixed-material solve {cycle:g}  ·  {grid.GetNumberOfCells():,} triangles  ·  Deformation scale $s=1$",
        fontsize=10.6, color="#475569", va="top",
    )
    figure.text(
        .046, .811,
        rf"Inclusion $\mu_A={mu_inside:g},\ d={d_inside:g}$     |     "
        rf"Matrix $\mu_A={mu_outside:g},\ d={d_outside:g}$",
        fontsize=10.1, color="#182230", va="top",
    )

    material_colors = ["#440154", "#fde725"]
    axes[0].tripcolor(plate, facecolors=inside_triangle.astype(int), shading="flat",
                     cmap=ListedColormap(material_colors), vmin=0, vmax=1, antialiased=False)
    axes[0].legend(
        handles=[
            Patch(color=material_colors[0], label=rf"Matrix $1/d={1 / d_outside:g}$"),
            Patch(color=material_colors[1], label=rf"Inclusion $1/d={1 / d_inside:g}$"),
        ],
        loc="upper left", bbox_to_anchor=(0, -.024), ncol=2, frameon=False,
        fontsize=7.6, borderaxespad=0, handlelength=1.15, columnspacing=1.2,
    )

    inc = fields["incompatibility"]
    full_limit = float(np.max(np.abs(inc))) or 1.0
    matrix_limit = max(.035, float(np.max(np.abs(inc[~inside]))))
    for ax, geometry, limit in ((axes[1], plate, full_limit), (axes[2], matrix, matrix_limit)):
        plot = ax.tripcolor(geometry, inc, shading="gouraud", cmap="RdBu_r",
                            norm=Normalize(-limit, limit))
        add_colorbar(figure, ax, plot, np.linspace(-limit, limit, 5), FuncFormatter(format_tick))
    axes[1].add_patch(Rectangle(tuple(zoom[:, 0]), 2 * half_width, 2 * half_width,
                                fill=False, linewidth=.85, linestyle=(0, (4, 3)),
                                edgecolor="#566578"))
    for ax, caption in ((axes[1], "Dashed square marks the close-up."),
                        (axes[2], "Gray area marks the inclusion.")):
        ax.text(0, -.065, caption, transform=ax.transAxes,
                fontsize=7.8, color="#475569", ha="left", va="top")

    bounds = full_bounds(points)
    for ax, title in zip(axes[:2], (r"Prescribed coefficient $1/d$",
                                   r"Signed incompatibility $\operatorname{inc}E$"), strict=True):
        ax.add_collection(LineCollection(outline, linewidths=.4, colors="#455468"))
        style_plate(ax, title, bounds, background="#edf1f4")
    style_plate(axes[2], "Close-up of incE outside the inclusion", zoom, background="#dbe1e8")
    for ax in axes:
        ax.add_collection(LineCollection(interface, linewidths=.45, colors="#455468"))
    figure.savefig(output, dpi=185, facecolor="white", bbox_inches="tight", pad_inches=.23)
    plt.close(figure)
