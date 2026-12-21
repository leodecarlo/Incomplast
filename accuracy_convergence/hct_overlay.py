"""Compare native fields on the intersections of the two meshes' HCT pieces."""
import ctypes
import math
from pathlib import Path

import libsupermesh
import numpy as np
from rtree.index import Index


def vertices(mesh):
    if mesh.coordinates.ufl_element().degree() != 1 or mesh.geometric_dimension != 2:
        raise ValueError("Adaptive transfer requires affine planar triangles")
    nodes = mesh.coordinates.cell_node_map().values[:mesh.cell_set.size]
    if nodes.shape != (mesh.cell_set.size, 3):
        raise ValueError("Expected a triangle coordinate map")
    return mesh.coordinates.dat.data_ro_with_halos[nodes]


def areas(points):
    edge = points[:, 1:] - points[:, :1]
    return abs(edge[:, 0, 0]*edge[:, 1, 1] - edge[:, 1, 0]*edge[:, 0, 1])/2


class NativeFieldSampler:
    """Reconstruct each HCT piece from native interior quadrature samples.

    On an affine triangle total strain is piecewise cubic and incompatibility
    is piecewise linear. Distinct polynomials are retained on the three pieces.
    """

    @staticmethod
    def monomials(x, y):
        return np.stack([x**i*y**j for i in range(4) for j in range(4-i)], axis=-1)

    def __init__(self, model):
        import firedrake as fd
        from FIAT.reference_element import UFCTriangle
        from finat.point_set import PointSet
        from finat.quadrature import QuadratureRule
        self.vertices = vertices(model.mesh)
        edges = self.vertices[:, 1:] - self.vertices[:, :1]
        jac = edges.transpose(0, 2, 1)
        self.inv_jac = np.linalg.inv(jac)
        # GL4 supplies 16 interior samples for each ten-coefficient cubic;
        # a second, disjoint set checks the reconstruction inside each piece.
        bary, local = [], []
        for order in (4, 3):
            z = (np.polynomial.legendre.leggauss(order)[0]+1)/2
            local.append(np.asarray([(s,(1-s)*t) for s in z for t in z]))
            for k in range(3):
                for a, b in local[-1]:
                    q = np.full(3, (1-a-b)/3)
                    q[(k+1)%3] += a
                    q[(k+2)%3] += b
                    bary.append(q)
        bary = np.array(bary)
        point_rule = QuadratureRule(PointSet(bary[:, 1:]), np.full(len(bary), .5/len(bary)), ref_el=UFCTriangle())
        space = fd.VectorFunctionSpace(model.mesh, "Quadrature", 6, quad_scheme=point_rule, dim=6)
        E, inc = model.fields()[3:]
        x, y = fd.SpatialCoordinate(model.mesh)
        sampled = fd.Function(space).interpolate(fd.as_vector((E[0,0], E[1,1], E[0,1], inc, x, y)))
        selected = sampled.dat.data_ro_with_halos[space.cell_node_map().values]
        expected_xy = np.einsum("pk,nkj->npj", bary, self.vertices)
        if not np.all(np.isfinite(selected)) or np.max(abs(selected[:,:,-2:]-expected_xy)) > 5e-13:
            raise ValueError("Native quadrature points differ from their physical coordinates")
        train = selected[:, :48, :4].reshape(-1, 3, 16, 4)
        holdout = selected[:, 48:, :4].reshape(-1, 3, 9, 4)
        self.coeff = np.einsum("ip,nkpf->nkif", np.linalg.pinv(self.monomials(*local[0].T)), train)
        expected = np.einsum("pi,nkif->nkpf", self.monomials(*local[1].T), self.coeff)
        max_defect = np.max(abs(expected-holdout), axis=(0,1,2))
        if np.any(max_defect > 1e-10 + 1e-9*np.max(abs(holdout), axis=(0,1,2))):
            raise ValueError(f"Native piece polynomial holdout failed: {max_defect}")
        self.holdout = max_defect.tolist()


def pieces(vertices):
    centre = vertices.mean(axis=1)
    result = np.stack([np.stack((centre, vertices[:, (k+1)%3], vertices[:, (k+2)%3]), axis=1)
                       for k in range(3)], axis=1).reshape(-1, 3, 2)
    a, b = (result[:, 1:] - result[:, :1]).transpose(1, 0, 2)
    reverse = a[:, 0]*b[:, 1] < a[:, 1]*b[:, 0]
    result[reverse] = result[reverse][:, ::-1]
    return np.ascontiguousarray(result)


def intersection_partition(ref, candidate):
    """Return the triangulated positive-area intersections and both piece indices."""
    include = Path(libsupermesh.get_include())
    if '#define LIBSUPERMESH_DOUBLE_PRECISION' not in (include/'libsupermesh.h').read_text():
        raise RuntimeError('The overlay requires the double-precision libsupermesh ABI')
    capacity = int(next(line.split()[2] for line in (include/'libsupermesh-c.h').read_text().splitlines()
                        if line.startswith('#define TRI_BUF_SIZE ')))
    intersect = libsupermesh.load().libsupermesh_intersect_tris_real
    array_arg = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
    intersect.argtypes = (array_arg, array_arg, array_arg, ctypes.POINTER(ctypes.c_int))
    intersect.restype = None
    buffer = np.empty((capacity, 3, 2))
    count = ctypes.c_int()
    def boxes(triangles):
        return np.column_stack((triangles.min(axis=1), triangles.max(axis=1)))
    tree = Index((i, box, None) for i, box in enumerate(boxes(candidate)))
    triangles, parents = [], []
    for i, box in enumerate(boxes(ref)):
        for j in tree.intersection(box):
            count.value = capacity
            intersect(ref[i], candidate[j], buffer, ctypes.byref(count))
            if not 0 <= count.value <= capacity:
                raise ValueError('Invalid libsupermesh intersection count')
            if count.value:
                triangles.append(buffer[:count.value].copy())
                parents.extend([(i, j)] * count.value)
    tree.close()
    if not triangles:
        raise ValueError('Meshes do not share a positive-area intersection')
    triangles, parents = np.concatenate(triangles), np.asarray(parents)
    area = areas(triangles)
    active = area > 0
    return triangles[active], parents[active], area[active]


def on_piece(sampler, physical, ids):
    """Use the assigned parent and polynomial piece for every integration point."""
    cell, piece = np.divmod(ids, 3)
    uv = np.einsum('nij,nqj->nqi', sampler.inv_jac[cell], physical-sampler.vertices[cell, 0, None])
    bary = np.concatenate((1-uv.sum(axis=2, keepdims=True), uv), axis=2)
    n = np.arange(len(ids))
    scale = bary[n, :, piece]
    a = bary[n, :, (piece+1)%3] - scale
    b = bary[n, :, (piece+2)%3] - scale
    if min(a.min(), b.min(), (1-a-b).min()) < -2e-9:
        raise ValueError('Overlay quadrature escaped a declared HCT piece')
    return np.einsum('nqp,npf->nqf', sampler.monomials(a, b), sampler.coeff[cell, piece])


def canonical_keys(vertices):
    """Use exactly equal physical vertices, independent of the local numbering."""
    order = np.lexsort((vertices[..., 1], vertices[..., 0]), axis=1)
    sorted_vertices = np.take_along_axis(vertices, order[..., None], axis=1)
    sorted_vertices[sorted_vertices == 0.0] = 0.0  # Canonicalize signed zero.
    geometry = np.ascontiguousarray(sorted_vertices, dtype=np.float64).reshape(-1, 6)
    keys = geometry.view(np.dtype((np.void, geometry.dtype.itemsize * 6))).ravel()
    if np.unique(keys).size != keys.size:
        raise ValueError("An overlay operand contains duplicate parent triangles")
    return keys, order


def build_overlay(coarse_vertices, fine_vertices):
    coarse_keys, coarse_order = canonical_keys(coarse_vertices)
    fine_keys, fine_order = canonical_keys(fine_vertices)
    _, same_coarse, same_fine = np.intersect1d(coarse_keys, fine_keys, assume_unique=True, return_indices=True)
    coarse_pieces, fine_pieces = pieces(coarse_vertices), pieces(fine_vertices)

    # The piece opposite a given physical vertex is the same on both meshes.
    # The original piece indices are needed to select the native polynomials.
    direct_coarse = (3 * same_coarse[:, None] + coarse_order[same_coarse]).ravel()
    direct_fine = (3 * same_fine[:, None] + fine_order[same_fine]).ravel()
    direct_cells = coarse_pieces[direct_coarse]
    direct_ids = np.column_stack((direct_coarse, direct_fine))
    direct_area = areas(direct_cells)
    coarse_remaining = np.ones(len(coarse_pieces), dtype=bool)
    fine_remaining = np.ones(len(fine_pieces), dtype=bool)
    coarse_remaining[direct_coarse] = False
    fine_remaining[direct_fine] = False
    coarse_indices = np.flatnonzero(coarse_remaining)
    fine_indices = np.flatnonzero(fine_remaining)
    if bool(len(coarse_indices)) != bool(len(fine_indices)):
        raise ValueError("Unmatched triangles occur on only one side of the overlay")
    if len(coarse_indices):
        children, parents, weights = intersection_partition(coarse_pieces[coarse_indices], fine_pieces[fine_indices])
        parents[:, 0] = coarse_indices[parents[:, 0]]
        parents[:, 1] = fine_indices[parents[:, 1]]
        cells = np.concatenate((direct_cells, children))
        ids = np.concatenate((direct_ids, parents))
        area = np.concatenate((direct_area, weights))
    else:
        cells, ids, area = direct_cells, direct_ids, direct_area

    closure = {}
    for column, (name, triangles) in enumerate((("coarse", coarse_pieces), ("fine", fine_pieces))):
        expected = areas(triangles)
        covered = np.bincount(ids[:, column], weights=area, minlength=len(expected))
        closure[name] = float(np.max(abs(covered / expected - 1)))
        if closure[name] > 1e-8:
            raise ValueError(f"Relative area missing from a {name} HCT piece: {closure[name]}")
    quality = dict(overlay_triangles=len(cells), area=float(area.sum()), relative_area_closure=closure,
                   identical_parent_triangles=len(same_coarse), directly_matched_pieces=len(direct_coarse),
                   intersected_coarse_pieces=len(coarse_indices), intersected_fine_pieces=len(fine_indices))
    return (cells, ids, area), quality


def close(value, expected, label, rtol=1e-10, atol=1e-13):
    if not math.isclose(value, expected, rel_tol=rtol, abs_tol=atol):
        raise ValueError(f"{label}: measured {value:.16g}, expected {expected:.16g}")


def quadrature():
    """Positive rule exact through degree six on a straight triangle."""
    z, w = np.polynomial.legendre.leggauss(4)
    z, w = (z+1)/2, w/2
    nodes = np.array([[(1-a)*(1-b), a, (1-a)*b] for a in z for b in z])
    weights = np.array([2*(1-a)*w[i]*w[j] for i, a in enumerate(z) for j in range(len(z))])
    return nodes, weights


def squared_norms(values, weights):
    """Frobenius norm of the symmetric total strain and scalar inc norm."""
    xx, yy, xy, inc = weights.ravel() @ (values.reshape(-1, 4)**2)
    return np.array([xx+yy+2*xy, inc])


def field_difference(absolute, fine_norm):
    return dict(absolute=float(absolute), fine_norm=float(fine_norm),
                relative=float(absolute/fine_norm) if fine_norm else None)


def integrate(triangles, areas, left, left_ids, right=None, right_ids=None):
    """Use a degree-six-exact rule for total strain squared and incompatibility squared."""
    nodes, weights = quadrature()
    totals = np.zeros((1 if right is None else 3, 2))
    for start in range(0, len(areas), 400):
        chunk = slice(start, start + 400)
        xy = nodes @ triangles[chunk]
        w = np.outer(areas[chunk], weights)
        a = on_piece(left, xy, left_ids[chunk])
        totals[0] += squared_norms(a, w)
        if right is not None:
            b = on_piece(right, xy, right_ids[chunk])
            totals[1] += squared_norms(b, w)
            totals[2] += squared_norms(b - a, w)
    return np.sqrt(totals)


def integrate_profile(overlay, coarse, fine, coarse_record, fine_record):
    cells, ids, area = overlay
    coarse_norm, fine_norm, difference = integrate(cells, area, coarse, ids[:, 0], fine, ids[:, 1])
    fields = {}
    for index, name in enumerate(("strain", "incompatibility")):
        for observed, record in ((coarse_norm, coarse_record), (fine_norm, fine_record)):
            close(observed[index], record["norms"][name], "overlay " + name + " norm",
                         rtol=1e-7, atol=1e-14)
        fields[name] = field_difference(difference[index], fine_norm[index])
        fields[name]["coarse_norm"] = float(coarse_norm[index])
    return fields
