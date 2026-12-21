"""Read and sample the planar VTK fields written by Incomplast."""

import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


def read_datasets(path):
    """Return pairs of time and VTU file from a Firedrake PVD file."""
    path = Path(path).resolve()
    datasets = [
        (float(item.attrib["timestep"]), path.parent / item.attrib["file"])
        for item in ET.parse(path).findall("./Collection/DataSet")
    ]
    if not datasets:
        raise ValueError(f"No datasets found in {path}")
    times = [time for time, _ in datasets]
    if not all(map(math.isfinite, times)) or len(set(times)) != len(times):
        raise ValueError(f"Dataset times must be finite and distinct in {path}")
    return sorted(datasets)


def read_vtk(path):
    """Read a serial unstructured VTK file."""
    from vtkmodules.vtkIOXML import vtkXMLUnstructuredGridReader

    path = Path(path)
    if path.suffix != ".vtu":
        raise ValueError(f"Expected a serial .vtu file, got {path}")
    if not path.is_file():
        raise FileNotFoundError(path)
    reader = vtkXMLUnstructuredGridReader()
    errors = []
    reader.AddObserver("ErrorEvent", lambda *args: errors.append(True))
    reader.SetFileName(str(path))
    reader.Update()
    grid = reader.GetOutput()
    if errors or reader.GetErrorCode() or grid.GetNumberOfCells() == 0:
        raise ValueError(f"VTK could not read a nonempty mesh from {path}")
    return grid


def _read_field(grid, name):
    """Return field values and whether they are stored once per cell."""
    from vtkmodules.util.numpy_support import vtk_to_numpy

    data = grid.GetCellData().GetArray(name) if name != "displacement" else None
    on_cells = data is not None
    if not on_cells:
        data = grid.GetPointData().GetArray(name)
    if data is None:
        raise ValueError(f"Field {name!r} is missing from this VTK file")
    values = np.asarray(vtk_to_numpy(data), dtype=float)
    count = grid.GetNumberOfCells() if on_cells else grid.GetNumberOfPoints()
    if values.shape[0] != count or not np.all(np.isfinite(values)):
        raise ValueError(f"Invalid values in VTK field {name!r}")
    if name == "displacement":
        if values.ndim != 2 or values.shape[1] not in (2, 3):
            raise ValueError("Displacement must have two or three components")
        if values.shape[1] == 3 and np.any(abs(values[:, 2]) > 1e-12):
            raise ValueError("Expected planar displacement")
        values = values[:, :2]
    elif values.ndim != 1:
        raise ValueError(f"Expected a scalar field for {name!r}")
    return values, on_cells


def _interpolation_weights(cell, sample_points, cache):
    kind, count = cell.GetCellType(), cell.GetNumberOfPoints()
    key = kind, count
    if key not in cache:
        from vtkmodules.vtkCommonDataModel import VTK_LAGRANGE_TRIANGLE, VTK_QUADRATIC_TRIANGLE, VTK_TRIANGLE

        if kind not in (VTK_TRIANGLE, VTK_QUADRATIC_TRIANGLE, VTK_LAGRANGE_TRIANGLE):
            raise ValueError(f"Expected a triangular VTK cell, got type {kind}")
        rows = []
        for point in sample_points:
            weights = [0.0] * count
            cell.InterpolateFunctions(point, weights)
            rows.append(weights)
        matrix = np.asarray(rows)
        if not np.all(np.isfinite(matrix)) or not np.allclose(matrix.sum(axis=1), 1, atol=1e-12, rtol=0):
            raise ValueError("Invalid VTK interpolation weights")
        cache[key] = matrix
    return cache[key]


def _point_ids(cell):
    return [cell.GetPointId(i) for i in range(cell.GetNumberOfPoints())]


def cell_values(grid, name):
    """Return one scalar per VTK cell, sampled at the centre for point fields."""
    values, on_cells = _read_field(grid, name)
    if values.ndim != 1:
        raise ValueError(f"Expected a scalar field for {name!r}")
    if on_cells:
        return values
    centres = [(1 / 3, 1 / 3, 0.0)]
    cache = {}
    sampled = np.empty(grid.GetNumberOfCells())
    for index in range(len(sampled)):
        cell = grid.GetCell(index)
        weights = _interpolation_weights(cell, centres, cache)[0]
        sampled[index] = weights @ values[_point_ids(cell)]
    return sampled


def _reference_subdivision(subdivisions):
    if subdivisions < 1:
        raise ValueError("Subdivisions must be positive")
    nodes = [(i, j) for i in range(subdivisions + 1) for j in range(subdivisions + 1 - i)]
    index = {node: number for number, node in enumerate(nodes)}
    triangles = []
    for i, j in nodes:
        if i + j < subdivisions:
            triangles.append([index[i, j], index[i + 1, j], index[i, j + 1]])
        if i + j < subdivisions - 1:
            triangles.append([index[i + 1, j], index[i + 1, j + 1], index[i, j + 1]])
    points = [(i / subdivisions, j / subdivisions, 0.0) for i, j in nodes]
    return np.asarray(points), np.asarray(triangles)


def sample_projected_fields(grid, required, subdivisions):
    """Sample each VTK cell separately and preserve jumps between cells."""
    from vtkmodules.util.numpy_support import vtk_to_numpy

    pcoords, local_triangles = _reference_subdivision(subdivisions)
    arrays = {name: _read_field(grid, name) for name in required}
    coordinates = np.asarray(vtk_to_numpy(grid.GetPoints().GetData()), dtype=float)
    if not np.all(np.isfinite(coordinates)) or np.any(abs(coordinates[:, 2]) > 1e-12):
        raise ValueError("Expected finite planar mesh coordinates")

    points, triangles = [], []
    samples = {name: [] for name in arrays}
    cache = {}
    for index in range(grid.GetNumberOfCells()):
        cell = grid.GetCell(index)
        weights = _interpolation_weights(cell, pcoords, cache)
        ids = _point_ids(cell)
        points.append((weights @ coordinates[ids])[:, :2])
        triangles.append(local_triangles + index * len(pcoords))
        for name, (values, on_cells) in arrays.items():
            sampled = np.full(len(pcoords), values[index]) if on_cells else weights @ values[ids]
            samples[name].append(sampled)

    xy = np.concatenate(points)
    tri = np.concatenate(triangles)
    a = xy[tri[:, 1]] - xy[tri[:, 0]]
    b = xy[tri[:, 2]] - xy[tri[:, 0]]
    determinant = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    if np.any(determinant == 0):
        raise ValueError("Degenerate triangle in the VTK mesh")
    clockwise = determinant < 0
    tri[clockwise] = tri[clockwise][:, [0, 2, 1]]
    return xy, tri, {name: np.concatenate(parts) for name, parts in samples.items()}


def boundary_edges(xy, tri):
    """Return outline edges, identifying coincident vertices across cells."""
    from scipy.spatial import cKDTree

    point_ids = np.arange(len(xy))
    pairs = cKDTree(xy).query_pairs(1e-10, output_type="ndarray")
    np.minimum.at(point_ids, pairs[:, 1], pairs[:, 0])
    edges = tri[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    _, first, counts = np.unique(
        np.sort(point_ids[edges], axis=1), axis=0, return_index=True, return_counts=True,
    )
    if np.any(counts > 2):
        raise ValueError("A display edge is shared by more than two triangles")
    return edges[first[counts == 1]]
