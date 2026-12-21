"""Planar mesh loading, boundary tags and conforming local refinement."""

from collections import Counter
from filecmp import cmp
from itertools import count
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np


def load_mesh(path, height):
    from firedrake import Mesh

    return label_exterior(Mesh(str(path)), height)


def label_exterior(mesh, height):
    """Tag the straight outside edges left, right, top, bottom as 1, 2, 3, 4."""
    from firedrake.cython import dmcommon

    if mesh.topological_dimension != 2 or mesh.geometric_dimension != 2:
        raise ValueError("Expected a planar triangle mesh")
    dm = mesh.topology_dm
    label = dmcommon.FACE_SETS_LABEL
    section, coords = dm.getCoordinateSection(), dm.getCoordinatesLocal()
    first, last = dm.getHeightStratum(1)
    if not dm.hasLabel(label):
        dm.createLabel(label)
    original_labels = dm.getLabelIdIS(label)
    old_tags = original_labels.indices.copy() if original_labels else ()
    tags = set()
    for face in dm.getStratumIS("exterior_facets", 1).indices:
        if first <= face < last:
            vertices = dm.vecGetClosure(section, coords, int(face)).reshape(2, 2)
            sides = (vertices[:, 0], vertices[:, 0] - 1,
                     vertices[:, 1] - height, vertices[:, 1])
            tag = next((i for i, side in enumerate(sides, 1)
                        if np.all(abs(side) < 1e-10)), 5)
            for old_tag in old_tags:
                dm.clearLabelValue(label, int(face), int(old_tag))
            dm.setLabelValue(label, int(face), tag)
            tags.add(tag)
    mesh.exterior_facets.unique_markers = sorted(tags)
    if not tags.issuperset({1, 2, 3, 4}):
        raise ValueError("Expected four straight outer edges on the Section 11 domain")
    return mesh


def edge(a, b):
    return (a, b) if a < b else (b, a)


def sides(triangle):
    a, b, c = triangle
    return (edge(a, b), edge(b, c), edge(c, a))


def min_angle(triangles):
    left = np.roll(triangles, 1, axis=1) - triangles
    right = np.roll(triangles, -1, axis=1) - triangles
    cross = left[..., 0]*right[..., 1] - left[..., 1]*right[..., 0]
    return float(np.rad2deg(np.arctan2(abs(cross), (left*right).sum(axis=2))).min())


def green_children(vertices, mid, points):
    """Split a neighboring triangle with one or two bisected edges."""
    split = [i for i, m in enumerate(mid) if m is not None]
    if len(split) == 1:
        i, = split
        a, b, c = np.roll(vertices, -i)
        return [(a, mid[i], c), (mid[i], b, c)]

    # a is incident on both bisected edges.
    i = (mid.index(None) + 2) % 3
    a, b, c = np.roll(vertices, -i)
    ab, ca = mid[i], mid[(i+2) % 3]
    alternatives = [[(ab, b, c), (ab, c, ca)], [(ab, b, ca), (b, c, ca)]]
    rest = max(alternatives, key=lambda t: min_angle(points[t]))
    return [(a, ab, ca), *rest]


def quality_closure(points, cells, requested):
    """Red-refine transition parents whose best green pattern is too thin."""
    physical = points[cells]
    cell_edges = [sides(triangle) for triangle in cells]
    quality_floor = min(5.0, min_angle(physical))
    marks = requested.copy()
    while True:
        marked_edges = {e for i in np.flatnonzero(marks) for e in cell_edges[i]}
        poor = []
        for i in np.flatnonzero(~marks):
            split = [j for j, e in enumerate(cell_edges[i]) if e in marked_edges]
            if len(split) not in (1, 2):
                continue
            triangle = physical[i]
            middle = (triangle + np.roll(triangle, -1, axis=0))/2
            mid = [j+3 if j in split else None for j in range(3)]
            coordinates = np.concatenate((triangle, middle))
            children = green_children(np.arange(3), mid, coordinates)
            if min_angle(coordinates[children]) + 1e-9 < quality_floor:
                poor.append(i)
        if not poor:
            return marks
        marks[poor] = True


def subdivide(points, cells, selected, max_cells=None):
    """Split all marked edges and absorb their midpoints in neighboring cells."""
    marked_edges = sorted({e for triangle in cells[selected] for e in sides(triangle)})
    if not marked_edges:
        raise ValueError("Local refinement requires at least one marked triangle")
    old_edges = Counter(e for triangle in cells for e in sides(triangle))
    # A parent with k bisected sides gets exactly 1+k children.
    predicted = len(cells) + sum(old_edges[e] for e in marked_edges)
    if max_cells is not None and predicted > max_cells:
        raise ValueError(f"Local refinement would produce {predicted} triangles, above the {max_cells}-triangle cap")

    mids = {e: len(points)+i for i, e in enumerate(marked_edges)}
    coordinates = np.concatenate((points, points[np.array(marked_edges)].mean(axis=1)))
    children = []
    for tri in cells:
        mid = [mids.get(e) for e in sides(tri)]
        count = 3 - mid.count(None)
        if count == 0:
            children.append(tri)
        elif count < 3:
            children.extend(green_children(tri, mid, coordinates))
        else:
            a, b, c = tri
            ab, bc, ca = mid
            children.extend([(a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)])

    children = np.asarray(children)
    physical = coordinates[children]
    a, b = (physical[:, 1:] - physical[:, :1]).transpose(1, 0, 2)
    determinant = a[:, 0]*b[:, 1] - a[:, 1]*b[:, 0]
    if len(children) != predicted or not np.isfinite(determinant).all() or (determinant == 0).any():
        raise ValueError("The subdivision has an invalid number or shape of children")
    clockwise = determinant < 0
    children[clockwise] = children[clockwise, ::-1]

    # Hanging edges show up as extra singly owned edges.
    expected_boundary = set()
    for (a, b), n in old_edges.items():
        if n == 1:
            m = mids.get((a, b))
            expected_boundary.update([(a, b)] if m is None else [edge(a, m), edge(m, b)])
    incidence = Counter(e for triangle in children for e in sides(triangle))
    boundary = {e for e, n in incidence.items() if n == 1}
    if max(incidence.values()) > 2 or boundary != expected_boundary:
        raise ValueError("The subdivision has an unmatched or nonmanifold edge")
    if min_angle(physical) + 1e-9 < min(5.0, min_angle(points[cells])):
        raise ValueError("A child triangle falls below the mesh quality floor")
    return coordinates, children, mids


def mesh_arrays(mesh):
    if (mesh.comm.size != 1 or mesh.topological_dimension != 2 or mesh.geometric_dimension != 2
            or mesh.coordinates.ufl_element().degree() != 1):
        raise ValueError("Local refinement requires affine planar triangles and one MPI rank")
    cells = mesh.coordinates.cell_node_map().values
    if cells.shape != (mesh.cell_set.size, 3):
        raise ValueError("Expected an affine triangle coordinate map")
    return mesh.coordinates.dat.data_ro, cells


def tagged_edges(mesh, cells):
    from firedrake.cython import dmcommon

    dm = mesh.topology_dm
    label = dmcommon.FACE_SETS_LABEL
    if not dm.hasLabel(label):
        return
    ids = dm.getLabelIdIS(label)
    tags = {int(tag): dm.getStratumIS(label, int(tag)).indices for tag in ids.indices} if ids else {}
    for facets in (mesh.exterior_facets, mesh.interior_facets):
        owners = facets.facet_cell_map.values
        numbers = facets.local_facet_dat.data_ro.reshape(owners.shape)
        for tag, points in tags.items():
            ids = np.flatnonzero(np.isin(facets.facets, points))
            for cell, opposite in zip(owners[ids, 0], numbers[ids, 0]):
                a, b = cells[cell, [(opposite+1) % 3, (opposite+2) % 3]]
                yield int(tag), edge(a, b)


def build_child(mesh, cells, points, children, midpoints):
    from firedrake import Mesh
    from firedrake.cython import dmcommon
    from firedrake.mesh import plex_from_cell_list

    dm = plex_from_cell_list(2, children, points, mesh.comm)
    first, _ = dm.getDepthStratum(0)
    dm.createLabel(dmcommon.FACE_SETS_LABEL)
    for tag, (a, b) in tagged_edges(mesh, cells):
        middle = midpoints.get((a, b))
        pieces = [(a, b)] if middle is None else [(a, middle), (middle, b)]
        for i, j in pieces:
            join = dm.getJoin([first+int(i), first+int(j)])
            if len(join) != 1:
                raise ValueError(f"Lost a child edge of traction facet tag {tag}")
            dm.setLabelValue(dmcommon.FACE_SETS_LABEL, join[0], tag)
    return Mesh(dm)


def refine_mesh(mesh, args):
    """Apply the pilot's rim and band masks for independently chosen pass counts."""
    if 5 not in mesh.exterior_facets.unique_markers:
        raise ValueError("Local refinement requires the perforated traction plate")
    levels = []
    for level in range(1, max(args.hole_levels, args.band_levels)+1):
        points, cells = mesh_arrays(mesh)
        physical = points[cells]
        rim = np.min(np.linalg.norm(physical-0.5, axis=2), axis=1) < args.rim_radius
        x, y = abs(physical.mean(axis=1)-0.5).T
        bands = ((x <= args.band_extent)
                 & (abs(y-(args.band_offset+args.band_slope*x)) <= args.band_half_width)
                 & ~rim)
        hole_marks = rim & (level <= args.hole_levels)
        band_marks = bands & (level <= args.band_levels)
        requested = hole_marks | band_marks
        marks = quality_closure(points, cells, requested)
        refined_points, children, midpoints = subdivide(points, cells, marks, args.max_cells)
        mesh = build_child(mesh, cells, refined_points, children, midpoints)
        levels.append(dict(level=level, parent_cells=len(cells), cells=len(children),
                           marked_hole=int(hole_marks.sum()), marked_bands=int(band_marks.sum()),
                           marked_quality=int((marks & ~requested).sum())))
    return mesh, levels


def mesh_filename(case, base_cells, added_cells=0):
    """Name an exported mesh by its base count and cumulative local additions."""
    return f"{case}-{base_cells}-{added_cells}.msh"


def mesh_base_count(case, path, input_cells):
    """Recover the base count of an already named mesh."""
    counts = re.fullmatch(
        rf"{re.escape(case)}-([1-9][0-9]*)-([0-9]+)(?:-[1-9][0-9]*)?", path.stem
    )
    if counts:
        base_cells, added_cells = map(int, counts.groups())
        if base_cells + added_cells == input_cells:
            return base_cells
    return input_cells


def save_mesh(mesh, path):
    """Save a tagged affine mesh in ASCII MSH 2.2 format."""
    from firedrake.cython import dmcommon

    points, cells = mesh_arrays(mesh)
    boundaries = sorted({item for item in tagged_edges(mesh, cells) if item[0] > 0})
    cell_tags = np.ones(len(cells), dtype=int)
    dm = mesh.topology_dm
    if dm.hasLabel(dmcommon.CELL_SETS_LABEL):
        for point in range(*dm.getHeightStratum(0)):
            tag = dm.getLabelValue(dmcommon.CELL_SETS_LABEL, point)
            if tag > 0:
                cell_tags[mesh._cell_numbering.getOffset(point)] = tag
    with Path(path).open("x") as stream:
        print("$MeshFormat", "2.2 0 8", "$EndMeshFormat", "$Nodes", len(points), sep="\n", file=stream)
        for i, (x, y) in enumerate(points, 1):
            print(i, format(x, ".17g"), format(y, ".17g"), 0, file=stream)
        print("$EndNodes", "$Elements", len(boundaries)+len(cells), sep="\n", file=stream)
        for i, (tag, (a, b)) in enumerate(boundaries, 1):
            print(i, 1, 2, tag, tag, int(a)+1, int(b)+1, file=stream)
        for i, ((a, b, c), tag) in enumerate(zip(cells, cell_tags), len(boundaries)+1):
            u, v = points[[b, c]] - points[a]
            if u[0]*v[1] - u[1]*v[0] < 0:
                b, c = c, b
            print(i, 2, 2, tag, tag, int(a)+1, int(b)+1, int(c)+1, file=stream)
        print("$EndElements", file=stream)


def save_refined_mesh(mesh, path):
    """Reuse an identical export or save the next available filename."""
    with TemporaryDirectory(dir=path.parent) as directory:
        staged = Path(directory) / path.name
        save_mesh(mesh, staged)
        for version in count(1):
            candidate = path if version == 1 else path.with_stem(f"{path.stem}-{version}")
            try:
                # The completed file becomes visible without replacing another mesh.
                candidate.hardlink_to(staged)
            except FileExistsError:
                if candidate.is_file() and cmp(staged, candidate, shallow=False):
                    return candidate, False
            else:
                return candidate, True
