"""Check the stored binary64 system using binary128 products and sums."""
from contextlib import contextmanager
import ctypes
from functools import lru_cache
import hashlib
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

GATE = 1e-8
SOURCE = Path(__file__).resolve().with_name("precision.c")


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def quad_sources():
    return {p.name: digest(p) for p in (Path(__file__), SOURCE)}


@lru_cache(maxsize=1)
def library():
    """Compile once per process. No binary or build directory is needed in the repository."""
    with TemporaryDirectory(prefix="hct-precision-") as directory:
        binary = Path(directory) / "precision.so"
        try:
            subprocess.run(["gcc", "-O3", "-std=gnu11", "-fPIC", "-shared", str(SOURCE),
                            "-o", str(binary), "-lquadmath", "-lm"], check=True)
        except (FileNotFoundError, subprocess.CalledProcessError) as error:
            raise RuntimeError("The binary128 check requires GCC and libquadmath.") from error
        return ctypes.CDLL(str(binary))


def return_free_heap():
    """Release unused pages between factorization and the independent audit on glibc."""
    trim = getattr(ctypes.CDLL(None), "malloc_trim", None)
    if trim is not None:
        trim(0)


@contextmanager
def serial_csr(matrix):
    """Borrow read-only CSR arrays for the installed PETSc serial AIJ matrix."""
    import numpy as np
    from firedrake.petsc import PETSc

    if (matrix.comm.size != 1 or matrix.getType() != "seqaij"
            or np.dtype(PETSc.IntType) != np.dtype(np.int32)
            or np.dtype(PETSc.ScalarType) != np.dtype(np.float64)):
        raise ValueError("This audit requires a serial, binary64 PETSc AIJ matrix with 32-bit indices")
    petsc = ctypes.CDLL(PETSc.__file__)
    integer = np.ctypeslib.as_ctypes_type(PETSc.IntType)
    index_pointer = ctypes.POINTER(integer)
    scalar_pointer = ctypes.POINTER(ctypes.c_double)
    ij_args = [ctypes.c_void_p, integer, ctypes.c_bool, ctypes.c_bool,
               ctypes.POINTER(integer), ctypes.POINTER(index_pointer),
               ctypes.POINTER(index_pointer), ctypes.POINTER(ctypes.c_bool)]
    array_args = [ctypes.c_void_p, ctypes.POINTER(scalar_pointer)]
    functions = ((petsc.MatGetRowIJ, ij_args), (petsc.MatRestoreRowIJ, ij_args),
                 (petsc.MatSeqAIJGetArrayRead, array_args), (petsc.MatSeqAIJRestoreArrayRead, array_args))
    for function, args in functions:
        function.argtypes = args
        function.restype = ctypes.c_int

    def checked(function, *args):
        error = function(*args)
        if error:
            raise RuntimeError(f"{function.__name__} returned PETSc error {error}")

    rows = integer()
    offsets, columns, values = index_pointer(), index_pointer(), scalar_pointer()
    done = ctypes.c_bool()
    handle = ctypes.c_void_p(matrix.handle)
    ij = (handle, 0, False, False, ctypes.byref(rows), ctypes.byref(offsets),
          ctypes.byref(columns), ctypes.byref(done))
    size = matrix.getSize()
    checked(petsc.MatGetRowIJ, *ij)
    if not done.value:
        raise ValueError("PETSc could not expose the matrix row structure")
    try:
        if size != (rows.value, rows.value):
            raise ValueError("Unexpected AIJ shape")
        pointer = np.ctypeslib.as_array(offsets, shape=(rows.value+1,))
        nnz = int(pointer[-1])
        indices = np.ctypeslib.as_array(columns, shape=(nnz,))
        checked(petsc.MatSeqAIJGetArrayRead, handle, ctypes.byref(values))
        try:
            entries = np.ctypeslib.as_array(values, shape=(nnz,))
            for array in (pointer, indices, entries):
                array.flags.writeable = False
            yield pointer, indices, entries
        finally:
            checked(petsc.MatSeqAIJRestoreArrayRead, handle, ctypes.byref(values))
    finally:
        checked(petsc.MatRestoreRowIJ, *ij)


def quad_check(matrix, state, rhs):
    """Evaluate the same stored system with binary128 products and sums."""
    import numpy as np

    compute = library().quad_residual
    integer = np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS")
    scalar = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS")
    pointer = ctypes.POINTER(ctypes.c_double)
    compute.argtypes = [ctypes.c_size_t, integer, integer, scalar, scalar, scalar, scalar, pointer, pointer]
    compute.restype = ctypes.c_int
    result, bound = ctypes.c_double(), ctypes.c_double()
    with serial_csr(matrix) as (offsets, columns, entries):
        x, b = state.array_r, rhs.array_r
        residual = np.empty_like(b)
        if len(x) != len(b) or len(offsets) != len(b)+1 or offsets[0] != 0:
            raise ValueError("Incompatible serial matrix and vectors")
        status = compute(len(b), offsets, columns, entries, x, b, residual,
                         ctypes.byref(result), ctypes.byref(bound))
    if status or not np.isfinite(result.value + bound.value):
        raise ArithmeticError(f"Binary128 matrix action failed with status {status}")
    return residual, result.value, bound.value


class Binary128Residual:
    """Check Ax-b and retain the best of up to three current-LU corrections."""

    def __init__(self):
        self.last = None

    def __call__(self, A, state, load, ksp=None):
        with state.dat.vec as x, load.dat.vec_ro as b:
            r, value, bound = quad_check(A, x, b)
            initial = best_value = value
            initial_bound = best_bound = bound
            steps = []
            if ksp is not None and value + bound > GATE / 2:
                best, rhs, delta = x.copy(), b.duplicate(), x.duplicate()
                try:
                    for _ in range(3):
                        rhs.array[:] = -r
                        delta.set(0)
                        ksp.solve(rhs, delta)
                        if ksp.getConvergedReason() <= 0:
                            raise RuntimeError("The MUMPS correction failed")
                        x.axpy(1, delta)
                        r, value, bound = quad_check(A, x, b)
                        steps.append({"value": value, "roundoff_bound": bound})
                        if value + bound < best_value + best_bound:
                            best_value, best_bound = value, bound
                            x.copy(best)
                        if best_value + best_bound <= GATE / 2:
                            break
                finally:
                    best.copy(x)
                    for vector in (best, rhs, delta):
                        vector.destroy()
        self.last = {
            "precision": "binary128", "initial": initial, "initial_roundoff_bound": initial_bound,
            "value": best_value, "roundoff_bound": best_bound, "corrections": steps,
        }
        return best_value + best_bound


def mumps_settings(snes, prefix, workspace=None):
    """Query the actual factor and verify the requested options reached MUMPS."""
    ksp = snes.getKSP()
    pc = ksp.getPC()
    if snes.getOptionsPrefix() != prefix or pc.getFactorSolverType() != "mumps":
        raise RuntimeError("The configured prefix or factor solver differs from the active one")
    factor = pc.getFactorMatrix()
    try:
        values = {i: int(factor.getMumpsIcntl(i)) for i in (7, 22, 23)}
    finally:
        factor.destroy()
    if workspace is not None and (values[22] != 1 or values[23] != workspace):
        raise RuntimeError(f"Out-of-core MUMPS workspace did not bind to {prefix}: {values}")
    return {"factor_package": "mumps", "options_prefix": prefix, "mumps_icntl": values}


def sweep_function():
    import numpy as np
    implement = library().coordinate_sweep
    index = np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS")
    scalar = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS")
    implement.argtypes = [ctypes.c_size_t, index, index, scalar, scalar, scalar, scalar,
                          ctypes.c_int, ctypes.POINTER(ctypes.c_size_t)]
    implement.restype = ctypes.c_int
    return implement


def polish_state(operator, x, b, gate):
    """Polish an actual serial binary64 PETSc Vec; restore the best certified iterate."""
    import numpy as np
    from scipy.sparse import csr_matrix

    r, norm, bound = quad_check(operator, x, b)
    start = best_upper = norm + bound
    best_residual, best_bound = norm, bound
    anchor = x.array_r.copy()
    best_x = anchor.copy()
    steps = []
    if start > gate:
        sweep = sweep_function()
        with serial_csr(operator) as (offsets, indices, data):
            columns = csr_matrix((data, indices, offsets), shape=operator.getSize(), copy=False).tocsc()
        columns.sum_duplicates()
        columns.sort_indices()
        best_r = r
        try:
            for i in range(16):
                changed = ctypes.c_size_t()
                rc = sweep(len(anchor), columns.indptr, columns.indices, columns.data, x.array,
                           anchor, best_r, i % 2, ctypes.byref(changed))
                if rc:
                    raise RuntimeError(f"CSC coordinate sweep failed with status {rc}")
                r, norm, bound = quad_check(operator, x, b)
                upper = norm + bound
                steps.append(dict(sweep=i+1, changed=changed.value, residual=norm, bound=bound))
                if upper < best_upper:
                    best_upper, best_r = upper, r
                    best_residual, best_bound = norm, bound
                    np.copyto(best_x, x.array_r)
                else:
                    np.copyto(x.array, best_x)
                if best_upper <= 0.9*gate or changed.value == 0:
                    break
        finally:
            np.copyto(x.array, best_x)
    difference = best_x - anchor
    anchor_norm, delta_norm = float(np.linalg.norm(anchor)), float(np.linalg.norm(difference))
    # Check the O(epsilon) bound again in wider arithmetic on the actual stored vector.
    wide = np.longdouble
    radius = 64 * (np.finfo(float).eps * np.abs(anchor.astype(wide)) + wide(np.finfo(float).smallest_subnormal))
    if np.any(np.abs(best_x.astype(wide) - anchor.astype(wide)) > radius):
        np.copyto(x.array, anchor)
        raise ArithmeticError("A polished degree of freedom left its original trust interval")
    return dict(initial_residual_upper=start, final_residual_upper=best_upper, sweeps=steps,
                final_residual=best_residual, final_roundoff_bound=best_bound,
                relative_coefficient_l2_change=delta_norm/anchor_norm if anchor_norm else None,
                absolute_coefficient_l2_change=delta_norm, changed_coefficients=int(np.count_nonzero(difference)),
                componentwise_bound="64*eps*abs(original coefficient)+64*minimum subnormal")


def field_change(model, delta_state):
    """Compute physical L2 norms directly from the native coefficient difference."""
    import firedrake as fd
    import numpy as np

    outcome = {}
    _, _, _, E, I = model.fields()
    _, _, _, dE, dI = model.fields(delta_state)
    for name, old, delta in (("total_strain", E, dE), ("incompatibility", I, dI)):
        magnitude = float(np.sqrt(fd.assemble(fd.inner(old, old) * model.dx)))
        change = float(np.sqrt(fd.assemble(fd.inner(delta, delta) * model.dx)))
        if not np.isfinite(change) or not np.isfinite(magnitude):
            raise ArithmeticError(f"Nonfinite {name} field norm for this correction")
        outcome[name] = dict(final_l2=magnitude, absolute_l2_change=change,
                             relative_l2_change=change/magnitude if magnitude else None)
    return outcome
