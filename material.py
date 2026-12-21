"""Independent DG0 material minimization; no Firedrake dependency.

Inputs Q and inc2 are nonnegative coefficients supplied by either the sampled
or integrated discretization. This module does not choose that discretization.
"""

from dataclasses import dataclass
import numbers

import numpy as np


ITERATION_LIMITS = {"barycentre": 200, "paper": 10, "converged": 200}
_LD = np.longdouble
_INF = _LD(np.inf)
_SUCCESS = ("exact_zero", "exact_branch", "floor", "converged")


@dataclass(frozen=True)
class MaterialUpdate:
    theta: np.ndarray
    theta_lower: np.ndarray
    theta_upper: np.ndarray
    error_bound: np.ndarray
    primal_derivative: np.ndarray
    kkt_violation: np.ndarray
    iterations: np.ndarray
    status: np.ndarray
    dual_r: np.ndarray

    @property
    def converged(self):
        return np.isin(self.status, _SUCCESS)


def _down(x):
    return np.nextafter(x, -_INF)


def _up(x):
    return np.nextafter(x, _INF)


@dataclass(frozen=True)
class _Interval:
    """Outward arithmetic for nonnegative products, quotients and square roots."""

    lo: np.ndarray
    hi: np.ndarray

    @classmethod
    def exact(cls, x):
        x = np.asarray(x, dtype=_LD)
        return cls(x, x)

    def __add__(self, other):
        return _Interval(_down(self.lo + other.lo), _up(self.hi + other.hi))

    def __sub__(self, other):
        return _Interval(_down(self.lo - other.hi), _up(self.hi - other.lo))

    def __mul__(self, other):
        return _Interval(np.maximum(0, _down(self.lo * other.lo)),
                         _up(self.hi * other.hi))

    def __truediv__(self, other):
        return _Interval(np.maximum(0, _down(self.lo / other.hi)),
                         _up(self.hi / other.lo))

    def sqrt(self):
        return _Interval(np.maximum(0, _down(np.sqrt(self.lo))),
                         _up(np.sqrt(self.hi)))

    def take(self, indices):
        return _Interval(self.lo[indices], self.hi[indices])


def _input(name, value, *, positive=False):
    """Accept real numeric data, rejecting positive values lost on conversion."""
    raw = np.asarray(value)
    if raw.dtype.kind not in "biufO":
        raise ValueError(f"{name} must contain real numbers")
    if raw.dtype.kind == "O":
        # Decimal is deliberately supported without making it a dependency.
        for item in raw.flat:
            if isinstance(item, (str, bytes, complex)) or not (
                isinstance(item, numbers.Number) or hasattr(item, "is_finite")
            ):
                raise ValueError(f"{name} must contain real numbers")
    try:
        with np.errstate(over="ignore", invalid="ignore"):
            converted = np.asarray(raw, dtype=np.float64)
        was_positive = raw > 0
        was_negative = raw < 0
    except (TypeError, ValueError, OverflowError, ArithmeticError) as exc:
        raise ValueError(f"{name} cannot be represented as binary64") from exc
    if np.any(was_positive & (converted == 0)):
        raise ValueError(f"{name}: positive input underflows binary64 conversion")
    if np.any(was_negative) or not np.all(np.isfinite(converted)):
        raise ValueError(f"{name} must be finite and nonnegative")
    if positive and np.any(converted <= 0):
        raise ValueError(f"{name} must be strictly positive")
    return converted


def _map_theta(r, A, C, floor):
    """Outward enclosure of max(floor, sqrt(A/(1-r))-C)."""
    denominator = _Interval.exact(1) - _Interval.exact(r)
    denominator = _Interval(np.maximum(0, denominator.lo), denominator.hi)
    value = (A / denominator).sqrt() - C
    return _Interval(np.maximum(floor, value.lo), np.maximum(floor, value.hi))


def _dual(r, A, B, C):
    s = (B / _Interval.exact(r)).sqrt()
    t = (A / (_Interval.exact(1) - _Interval.exact(r))).sqrt()
    return s - t + C


def _export_interval(theta, lower, upper, floor):
    """Include rounding of both the returned theta and exported interval."""
    with np.errstate(over="ignore", invalid="ignore"):
        value = np.maximum(floor.astype(float), theta.astype(float))
        lo = np.maximum(floor.astype(float),
                        np.nextafter(lower.astype(float), -np.inf))
        hi = np.nextafter(upper.astype(float), np.inf)
        error = np.maximum(np.abs(value.astype(_LD) - lo.astype(_LD)),
                           np.abs(hi.astype(_LD) - value.astype(_LD)))
        error = np.nextafter(error.astype(float), np.inf)
    return value, lo, hi, error


def update_material(Q, inc2, *, mu0, k, gamma, theta_min,
                    mode="converged", max_iterations=None,
                    atol=1e-10, rtol=1e-8):
    """Minimize k*Q/(theta+k/mu0) + inc2/(2*theta) + gamma*theta.

    All six inputs broadcast, with Q, inc2 >= 0 and the other inputs > 0.
    Numeric conversion to binary64 is explicit; positive underflow is rejected.
    Results have the broadcast shape, including 0-D arrays for scalar inputs.

    The caller supplies the sampled or averaged inputs. Paper mode counts
    the initial evaluation as sweep one, as in the original baseline. The
    other modes count accepted Newton or bisection steps after initialization.
    Reaching the limit alone does not establish convergence.

    The interval enclosure assumes correctly rounded elementary IEEE arithmetic
    and sqrt, with gradual underflow. It bounds the binary64 input problem, not
    the pre-conversion data, quadrature error, or outer iteration error.
    """
    if mode not in ITERATION_LIMITS:
        raise ValueError(f"Unknown material update mode: {mode}")
    paper = mode == "paper"
    limit = ITERATION_LIMITS[mode]
    if max_iterations is None:
        max_iterations = 30 if mode == "barycentre" else limit
    if (isinstance(max_iterations, bool)
            or not isinstance(max_iterations, (int, np.integer))
            or not 1 <= max_iterations <= limit):
        raise ValueError(f"max_iterations must be an integer from 1 to {limit}")
    if not np.isfinite(atol) or not np.isfinite(rtol) or atol < 0 or rtol < 0:
        raise ValueError("atol and rtol must be finite and nonnegative")
    arrays = np.broadcast_arrays(*[
        _input(name, value, positive=name not in ("Q", "inc2"))
        for name, value in (("Q", Q), ("inc2", inc2), ("mu0", mu0),
                            ("k", k), ("gamma", gamma), ("theta_min", theta_min))
    ])
    shape = arrays[0].shape
    q, inc, mu, kval, gam, floor = [x.astype(_LD).ravel() for x in arrays]
    n = q.size
    I = _Interval.exact
    with np.errstate(over="ignore", divide="ignore", invalid="ignore", under="ignore"):
        A = I(kval) * I(q) / I(gam)
        B = I(inc) / (I(2) * I(gam))
        C = I(kval) / I(mu)
        an = kval * q / gam
        bn = inc / (2 * gam)
        cn = kval / mu
        # Exact zero is known from the inputs, not a tolerance or rounded product.
        a_zero, b_zero = q == 0, inc == 0
        A = _Interval(np.where(a_zero, 0, A.lo), np.where(a_zero, 0, A.hi))
        B = _Interval(np.where(b_zero, 0, B.lo), np.where(b_zero, 0, B.hi))
        theta = floor.copy()
        lower, upper = floor.copy(), floor.copy()
        status = np.full(n, "pending", dtype="U32")
        iterations = np.zeros(n, dtype=np.int32)
        dual_r = np.full(n, np.nan, dtype=_LD)
        zero = a_zero & b_zero
        status[zero] = "exact_zero"

        # The analytic branches still carry arithmetic and output-rounding bounds.
        only_b = a_zero & ~b_zero
        only_a = ~a_zero & b_zero
        if np.any(only_b):
            root = B.sqrt()
            theta[only_b] = np.maximum(floor[only_b], np.sqrt(bn[only_b]))
            lower[only_b] = np.maximum(floor[only_b], root.lo[only_b])
            upper[only_b] = np.maximum(floor[only_b], root.hi[only_b])
        if np.any(only_a):
            root = A.sqrt() - C
            theta[only_a] = np.maximum(floor[only_a], np.sqrt(an[only_a]) - cn[only_a])
            lower[only_a] = np.maximum(floor[only_a], root.lo[only_a])
            upper[only_a] = np.maximum(floor[only_a], root.hi[only_a])
        status[only_a | only_b] = "exact_branch"

        general = ~a_zero & ~b_zero
        floor_sum = I(floor) + C
        d_floor = I(1) - A / (floor_sum * floor_sum) - B / (I(floor) * I(floor))
        at_floor = general & (d_floor.lo >= 0)
        status[at_floor] = "floor"
        active = general & ~at_floor
        finite_coefficients = (np.isfinite(A.hi) & np.isfinite(B.hi)
                               & np.isfinite(C.hi) & (A.lo > 0) & (B.lo > 0))
        failed = active & ~finite_coefficients
        status[failed] = "representability_failure"
        theta[failed], upper[failed] = np.nan, np.inf
        active[failed] = False

        # r_star is used only via a rounded-down lower bound; 1 is an analytic
        # endpoint with g -> -infinity, never an evaluation point.
        star = I(1) - A / (C * C)
        left = np.maximum(_LD(0), star.lo)
        right = np.ones(n, dtype=_LD)
        if not paper:
            # At the unconstrained root, A/(theta+C)^2 + B/theta^2 = 1.
            # Both terms are nonnegative. Bound theta first, then r = B/theta^2.
            t_min = I(np.maximum((A.sqrt() - C).lo, B.sqrt().lo))
            lower[active] = np.maximum(floor, t_min.lo)[active]
            upper[active] = np.maximum(floor, (A + B).sqrt().hi)[active]
            z = t_min + C
            left[active] = np.maximum(0, (I(1) - A / (z * z)).lo)[active]
            right[active] = np.minimum(1, (B / (t_min * t_min)).hi)[active]
        rmax = np.nextafter(_LD(1), _LD(0))
        idx = np.flatnonzero(active)
        if paper and idx.size:
            gmax = _dual(np.full(idx.size, rmax), A.take(idx), B.take(idx), C.take(idx))
            beyond = idx[gmax.lo > 0]
            status[beyond] = "representability_failure"
            theta[beyond], upper[beyond] = np.nan, np.inf
            active[beyond] = False
            finite_right = idx[gmax.hi < 0]
            right[finite_right] = rmax
        r = np.minimum(left + (right - left) / 2, rmax)

        for step in range(1 if paper else 0, max_iterations + 1):
            idx = np.flatnonzero(active)
            if not idx.size:
                break
            x = r[idx]
            ai, bi, ci = A.take(idx), B.take(idx), C.take(idx)
            decreasing = (bi / I(x)).sqrt()
            increasing = (ai / (I(1) - I(x))).sqrt()
            g = decreasing - increasing + ci
            positive, negative = g.lo > 0, g.hi < 0
            left[idx[positive]] = x[positive]
            right[idx[negative]] = x[negative]
            # An interval containing zero supplies no certified sign; preserve
            # the bracket and sample its farther half on the next sweep.
            ambiguous = ~(positive | negative)
            dual_r[idx] = x
            if paper:
                theta[idx] = np.maximum(floor[idx], np.sqrt(an[idx] / (1 - x)) - cn[idx])
                lower[idx] = _map_theta(left[idx], ai, ci, floor[idx]).lo
                upper[idx] = _map_theta(right[idx], ai, ci, floor[idx]).hi
            else:
                # The two expressions coincide at the root. At any trial x,
                # their values enclose theta even when the sign is uncertain.
                increasing = increasing - ci
                low = np.minimum(increasing.lo, decreasing.lo)
                high = np.maximum(increasing.hi, decreasing.hi)
                lower[idx] = np.maximum(lower[idx], low)
                upper[idx] = np.minimum(upper[idx], np.maximum(floor[idx], high))
                theta[idx] = lower[idx] + (upper[idx] - lower[idx]) / 2
            iterations[idx] = step
            value, _, _, error = _export_interval(theta[idx], lower[idx], upper[idx], floor[idx])
            tolerance = _LD(atol) + _LD(rtol) * np.maximum(floor[idx], np.abs(value.astype(_LD)))
            done = np.isfinite(value) & np.isfinite(error) & (error.astype(_LD) <= tolerance)
            status[idx[done]] = "converged"
            active[idx[done]] = False
            if not paper and step == max_iterations:
                break
            width = right[idx] - left[idx]
            sn = np.sqrt(bn[idx] / x)
            tn = np.sqrt(an[idx] / (1 - x))
            gn = sn - tn + cn[idx]
            derivative = -sn / (2 * x) - tn / (2 * (1 - x))
            correction = -gn / derivative
            proposed = x + correction
            # A root can be very close to an endpoint. Only the historical
            # paper update excludes the outer 10% of the current bracket.
            margin = width / 10 if paper else 0
            safe = (np.isfinite(proposed) & (np.abs(correction) <= width / 2)
                    & (proposed > left[idx] + margin)
                    & (proposed < right[idx] - margin))
            midpoint = left[idx] + width / 2
            next_r = np.where(safe, proposed, midpoint)
            farther = np.where(x - left[idx] >= right[idx] - x, left[idx], right[idx])
            next_r = np.where(ambiguous, x + (farther - x) / 2, next_r)
            stalled = active[idx] & ((next_r <= left[idx]) | (next_r >= right[idx])
                                      | (next_r == x) | ~np.isfinite(next_r))
            status[idx[stalled]] = "roundoff_limit"
            active[idx[stalled]] = False
            r[idx] = next_r

        status[active] = "iteration_limit"
        value, lo, hi, error = _export_interval(theta, lower, upper, floor)
        exact_floor = zero | at_floor
        value[exact_floor] = floor[exact_floor].astype(float)
        lo[exact_floor] = hi[exact_floor] = value[exact_floor]
        error[exact_floor] = 0
        tolerance = _LD(atol) + _LD(rtol) * np.maximum(floor, np.abs(value.astype(_LD)))
        branch_roundoff = (only_a | only_b) & (~np.isfinite(error) | (error.astype(_LD) > tolerance))
        status[branch_roundoff] = "roundoff_limit"
        unrepresentable = ~np.isfinite(value) | ~np.isfinite(an) | ~np.isfinite(bn) | ~np.isfinite(cn)
        status[unrepresentable] = "representability_failure"
        value[unrepresentable], error[unrepresentable] = np.nan, np.inf
        derivative = gam * (1 - an / (value.astype(_LD) + cn)**2 - bn / value.astype(_LD)**2)
        kkt = np.where(value.astype(_LD) == floor, np.maximum(-derivative, 0), np.abs(derivative))

    def shaped(x):
        return np.asarray(x).reshape(shape)

    return MaterialUpdate(*map(shaped, (value, lo, hi, error, derivative.astype(float),
                                        kkt.astype(float), iterations, status, dual_r)))
