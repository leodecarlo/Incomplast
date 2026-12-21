/* Check a stored real binary64 CSR system using IEEE binary128 arithmetic. */
#include <float.h>
#include <stddef.h>
#include <stdint.h>
#include <quadmath.h>

int quad_residual(size_t rows, const int32_t *offsets, const int32_t *columns,
                  const double *entries, const double *x, const double *b,
                  double *residual, double *relative, double *error_bound)
{
    __float128 sum_residual2 = 0, sum_rhs2 = 0, sum_errors2 = 0;
    for (size_t i = 0; i < rows; ++i) {
        const __float128 rhs = b[i];
        __float128 r = -rhs, magnitude = fabsq(rhs);
        const int32_t first = offsets[i], stop = offsets[i + 1];
        if (first < 0 || first > stop)
            return 1;
        for (int32_t j = first; j < stop; ++j) {
            if (columns[j] < 0 || (size_t)columns[j] >= rows)
                return 2;
            /* The product of binary64 operands fits exactly in binary128. */
            const __float128 product = (__float128)entries[j] * x[columns[j]];
            r += product;
            magnitude += fabsq(product);
        }
        if (!finiteq(r) || !finiteq(magnitude))
            return 3;
        /* Bound the sequential summation error using an inflated row magnitude. */
        const __float128 neps = ((__float128)(stop - first) + 2) * FLT128_EPSILON;
        const __float128 bound = 4 * neps / (1 - neps) * magnitude;
        residual[i] = (double)r;
        sum_rhs2 += rhs * rhs;
        sum_residual2 += r * r;
        sum_errors2 += bound * bound;
    }
    if (!(sum_rhs2 > 0) || !finiteq(sum_rhs2) || !finiteq(sum_residual2) || !finiteq(sum_errors2))
        return 4;
    const __float128 ratio = sqrtq(sum_residual2 / sum_rhs2);
    /* Include error in the positive reductions, square root and binary64 export. */
    const __float128 bound = sqrtq(sum_errors2 / sum_rhs2) * (1 + 8 * rows * FLT128_EPSILON)
                           + ratio * (16 * rows * FLT128_EPSILON + 8 * DBL_EPSILON);
    *relative = (double)ratio;
    *error_bound = (double)bound;
    return 0;
}

/* One bounded coordinate descent sweep on ||Ax-b||^2 using the actual CSC columns.
 * initial contains freshly evaluated Ax-b (binary128 rows rounded to binary64).
 * x and anchor are the native binary64 unknowns, with anchor fixed over all sweeps.
 */
#include <math.h>
#include <stdlib.h>

int coordinate_sweep(size_t n, const int32_t *colptr, const int32_t *rows,
                     const double *values, double *x, const double *anchor,
                     const double *initial, int backward, size_t *changed)
{
    if (!n || n > INT32_MAX || colptr[0] != 0 || LDBL_MANT_DIG <= DBL_MANT_DIG)
        return 1;
    long double *r = malloc(n * sizeof(*r));
    if (!r) return 2;
    for (size_t j = 0; j < n; ++j) {
        if (!isfinite(initial[j]) || !isfinite(x[j]) || !isfinite(anchor[j]) ||
            colptr[j] > colptr[j+1]) {
            free(r);
            return 3;
        }
        r[j] = initial[j];
    }
    *changed = 0;
    for (size_t k = 0; k < n; ++k) {
        size_t j = backward ? n-1-k : k;
        long double dot = 0, norm2 = 0;
        for (int32_t p = colptr[j]; p < colptr[j+1]; ++p) {
            if (rows[p] < 0 || (size_t)rows[p] >= n || !isfinite(values[p]) ||
                (p > colptr[j] && rows[p-1] >= rows[p])) {
                free(r);
                return 4;
            }
            const long double v = values[p];
            dot += v * r[rows[p]];
            norm2 += v * v;
        }
        if (norm2 == 0) continue;
        if (!isfinite(norm2) || !isfinite(dot)) {
            free(r);
            return 5;
        }
        const long double centre = anchor[j];
        const long double radius = 64 * (DBL_EPSILON * fabsl(centre) + (long double)DBL_TRUE_MIN);
        const long double ideal = (long double)x[j] - dot/norm2;
        const double candidate = (double)fminl(centre+radius, fmaxl(centre-radius, ideal));
        const double trial[] = {candidate, nextafter(candidate, INFINITY), nextafter(candidate, -INFINITY)};
        double best = x[j];
        long double best_change = 0;
        for (unsigned v = 0; v < sizeof(trial)/sizeof(trial[0]); ++v) {
            if (!isfinite(trial[v]) || fabsl((long double)trial[v]-centre) > radius) continue;
            const long double delta = (long double)trial[v] - x[j];
            const long double change = delta * (2*dot + delta*norm2);
            if (change < best_change) {
                best = trial[v];
                best_change = change;
            }
        }
        if (best != x[j]) {
            const long double delta = (long double)best - x[j];
            for (int32_t p = colptr[j]; p < colptr[j+1]; ++p)
                r[rows[p]] += delta * values[p];
            x[j] = best;
            ++*changed;
        }
    }
    free(r);
    return 0;
}
