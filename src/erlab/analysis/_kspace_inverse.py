"""Continuous inversion of the emission direction on a fixed cut.

Angles inside the solvers are in radians. For a deflector analyzer, the basis
matrix maps (cos(eta), alpha sinc(eta), beta sinc(eta)) to the direction cosines
(u, v, w) along the slit, transverse to the slit and normal to the sample surface.
Here eta = hypot(alpha, beta), sinc(eta) = sin(eta) / eta and sinc(0) = 1.
"""

import math
import threading

import numba
import numpy as np

_EPS = np.finfo(float).eps
_ROUNDOFF = 64 * _EPS
_BLOCK_SIZE = 8192


def _use_parallel(size):
    """Leave parallelism to the scheduler when running in a worker thread."""
    return (
        size >= 2 * _BLOCK_SIZE
        and threading.current_thread() is threading.main_thread()
    )


@numba.njit(cache=True)
def _projection(a, b, c0, ca, cb):
    """Projected direction cosine and its derivative with respect to alpha."""
    r2 = a * a + b * b
    r = math.sqrt(r2)
    cos = math.cos(r)
    sinc = math.sin(r) / r if r else 1.0
    # (d sinc(r) / dr) / r has a removable singularity at the origin.
    slope = (cos - sinc) / r2 if r2 > 1e-6 else -1 / 3 + r2 / 30 - r2 * r2 / 840
    w = ca * a + cb * b
    return c0 * cos + w * sinc, (ca - c0 * a) * sinc + w * a * slope


@numba.njit(cache=True)
def _root(lo, hi, b, c0, ca, cb, target):
    """Return the angle and local slope on one monotonic branch."""
    left, dl = _projection(lo, b, c0, ca, cb)
    right, dr = _projection(hi, b, c0, ca, cb)
    left -= target
    right -= target
    tol = 32 * _EPS
    if abs(left) <= tol:
        return lo, dl
    if abs(right) <= tol:
        return hi, dr
    if (left < 0) == (right < 0):
        return np.nan, np.nan
    if b == 0.0:
        # c0 cos(a) + ca sin(a) = target.
        radius = math.hypot(c0, ca)
        u = target / radius
        a = math.atan2(ca, c0) - math.copysign(math.acos(min(1.0, max(-1.0, u))), right)
        a += 2 * math.pi * round(((lo + hi) / 2 - a) / (2 * math.pi))
        return a, radius * math.sqrt(max(0.0, 1.0 - u * u))

    a = lo + (hi - lo) * left / (left - right)
    for i in range(64):
        value, slope = _projection(a, b, c0, ca, cb)
        residual = value - target
        if abs(residual) <= tol and (
            abs(residual) <= 4 * _EPS * abs(slope) or hi - lo <= 4 * _EPS
        ):
            return a, slope
        if (residual < 0) == (left < 0):
            lo = a
        else:
            hi = a
        # Finish by bisection if Newton stalls or leaves the bracket.
        step = a - residual / slope if slope and i < 8 else lo
        a = step if lo < step < hi else (lo + hi) / 2
    raise ValueError("Deflector inversion did not converge on the measured interval.")


@numba.extending.register_jitable(inline="always")
def _energy_roundoff(w, du, dw, det):
    """Relative error in the kinetic energy inferred from s = k u and p = k w."""
    # dk = (w' ds - u' dp) / det. Recovering p from p² loses precision
    # near grazing emission, but that loss matters only in proportion to u'.
    amplification = np.abs(dw) + np.abs(du) / np.maximum(np.abs(w), math.sqrt(_EPS))
    return np.maximum(
        _ROUNDOFF, 8 * _EPS * amplification / np.maximum(np.abs(det), 1e-12)
    )


@numba.extending.register_jitable(inline="always")
def _solve_impl(s, p, beta, lo, hi, slit, normal, hv):
    out = np.empty(s.size)
    slope = np.empty(s.size)
    error = np.full(s.size if hv else 0, _ROUNDOFF)
    for i in numba.prange(s.size):
        if not (np.isfinite(s[i]) and np.isfinite(p[i]) and np.isfinite(beta[i])):
            out[i] = slope[i] = np.nan
            continue
        if hv:
            # Eliminate the momentum magnitude without dividing by k_perp.
            c0 = p[i] * slit[0] - s[i] * normal[0]
            ca = p[i] * slit[1] - s[i] * normal[1]
            cb = p[i] * slit[2] - s[i] * normal[2]
            target = 0.0
        else:
            c0, ca, cb = slit
            target = s[i]
        out[i], slope[i] = _root(lo, hi, beta[i], c0, ca, cb, target)
        if hv and np.isfinite(out[i]):
            u, du = _projection(out[i], beta[i], slit[0], slit[1], slit[2])
            w, dw = _projection(out[i], beta[i], normal[0], normal[1], normal[2])
            det = u * dw - w * du
            slope[i] = w * det
            if lo < out[i] < hi:
                error[i] = _energy_roundoff(w, du, dw, det)
            else:
                # With a known endpoint angle, k² = (s² + p²) / (u² + w²).
                error[i] = max(_ROUNDOFF, 8 * _EPS / max(u * u + w * w, 1e-12))
    return out, slope, error


@numba.njit(cache=True, nogil=True, parallel=True)
def _parallel(s, p, beta, lo, hi, slit, normal, hv):
    return _solve_impl(s, p, beta, lo, hi, slit, normal, hv)


@numba.njit(cache=True, nogil=True)
def _serial(s, p, beta, lo, hi, slit, normal, hv):
    return _solve_impl(s, p, beta, lo, hi, slit, normal, hv)


@numba.njit(cache=True)
def _slope(a, b, slit, normal, hv):
    u, du = _projection(a, b, slit[0], slit[1], slit[2])
    if not hv:
        return du, 1.0
    w, dw = _projection(a, b, normal[0], normal[1], normal[2])
    # Numerator of the derivative of atan2(u, w).
    return w * du - u * dw, w


@numba.njit(cache=True)
def _invertible(beta, lo, hi, slit, normal, hv):
    """Certify a single branch, refining only near a turn or the horizon."""
    tol = 1e-12
    # For a unit vector rotated by exp(alpha A + beta B), each derivative
    # with respect to alpha has norm <= 1 (the rotation generators have
    # unit norm). Thus |d³u/dα³| <= 1 and |(w u' - u w')''| <= 2. Linear
    # interpolation of either slope has error <= 2 * (hi - lo)**2 / 8.
    # For physical angles a stack of 32 bisections exceeds this precision.
    stack = np.empty((32, 3))
    for b in beta:
        if not np.isfinite(b):
            continue
        left = lo
        dl, wl = _slope(lo, b, slit, normal, hv)
        dr, wr = _slope(hi, b, slit, normal, hv)
        if max(abs(dl), abs(dr)) <= tol:
            mid, _ = _slope((lo + hi) / 2, b, slit, normal, hv)
            if abs(mid) <= tol:
                return False
            sign = np.sign(mid)
        else:
            sign = np.sign(dl if abs(dl) > abs(dr) else dr)
        stack[0] = hi, dr, wr
        n = 1
        while n:
            right, dr, wr = stack[n - 1]
            lower = min(sign * dl, sign * dr, wl, wr)
            if lower < -tol:
                return False
            if lower + tol >= (right - left) ** 2 / 4:
                left, dl, wl = right, dr, wr
                n -= 1
            else:
                if n == len(stack):
                    return False
                center = (left + right) / 2
                dc, wc = _slope(center, b, slit, normal, hv)
                stack[n] = center, dc, wc
                n += 1
    return True


def _angles(s, p, beta, interval, basis, *, hv):
    lo, hi = interval
    slit, _, normal = basis
    shape = np.broadcast_shapes(np.shape(s), np.shape(p), np.shape(beta))
    # A missing orientation has no projection to test for a turn.
    if not np.isfinite(basis).all():
        return np.full(shape, np.nan), np.nan, np.full(shape, np.nan) if hv else None
    if not _invertible(np.asarray(beta, dtype=float).ravel(), lo, hi, slit, normal, hv):
        raise ValueError(
            "The deflector cut is not invertible on the measured angle interval. "
            "Check for a non-physical angle value or offset in the metadata."
        )
    arrays = (
        np.broadcast_to(np.asarray(x, dtype=float), shape).ravel() for x in (s, p, beta)
    )
    solve = _parallel if _use_parallel(math.prod(shape)) else _serial
    alpha, slope, error = solve(*arrays, lo, hi, slit, normal, hv)
    return (
        alpha.reshape(shape),
        slope.reshape(shape),
        error.reshape(shape) if hv else None,
    )


@numba.njit(cache=True, nogil=True)
def _restore_samples(values, tolerance, axis, mask_outside, start, stop):
    low, high = axis[0], axis[-1]
    last = len(axis) - 1
    scale = last / (high - low)
    left, right = axis[0], axis[1]
    for i in range(start, stop):
        x = values.flat[i]
        # Adjacent binding energies often land in the same measured interval.
        if (x < left and left > low) or (x > right and right < high):
            # Estimate the interval in constant time on a uniform grid.
            # Check the actual samples before using it on an uneven axis.
            j = int(min(last, max(1.0, (x - low) * scale + 1)))
            if x < axis[j - 1] or x > axis[j]:
                j = min(max(1, np.searchsorted(axis, x)), last)
            left, right = axis[j - 1], axis[j]
        nearest = left if x - left < right - x else right
        distance = abs(x - nearest)
        # If roundoff covers half the interval, even an ordinary interpolated
        # point could be mistaken for a measured sample.
        if distance <= tolerance.flat[i] < 0.5 * (right - left):
            values.flat[i] = nearest
        elif mask_outside and (x < low or x > high):
            values.flat[i] = np.nan


@numba.njit(cache=True, nogil=True, parallel=True)
def _restore_parallel(values, tolerance, axis, mask_outside):
    for block in numba.prange((values.size + _BLOCK_SIZE - 1) // _BLOCK_SIZE):
        start = block * _BLOCK_SIZE
        _restore_samples(
            values,
            tolerance,
            axis,
            mask_outside,
            start,
            min(start + _BLOCK_SIZE, values.size),
        )


def restore_samples(values, tolerance, axis, mask_outside):
    """Restore measured positions within roundoff on an ascending axis."""
    tolerance = np.broadcast_to(tolerance, values.shape)
    if _use_parallel(values.size):
        _restore_parallel(values, tolerance, axis, mask_outside)
    else:
        _restore_samples(values, tolerance, axis, mask_outside, 0, values.size)


def cut_degrees(alpha, slope, *, axis):
    """Keep roundoff from giving a missing neighboring pixel positive weight."""
    degrees = np.asarray(np.rad2deg(alpha))
    # A projection error produces an angle error inversely proportional to
    # the local slope. For photon energy scans, d(alpha) = (u dp - w ds) / (k det).
    # Recovering p from p² adds a factor of 1 / |w| near grazing emission.
    error = 8 * _EPS / np.maximum(np.abs(slope), math.sqrt(_EPS))
    tol = np.maximum(
        np.rad2deg(error), _ROUNDOFF * max(90.0, abs(axis[0]), abs(axis[-1]))
    )
    restore_samples(degrees, tol, axis, mask_outside=False)
    return degrees


def deflector_cut(k, beta, slit, *, axis, basis):
    """Invert a cut at known kinetic energy, including a varying deflection."""
    alpha, slope, _ = _angles(
        slit / k,
        1.0,
        np.deg2rad(beta),
        np.deg2rad([axis[0], axis[-1]]),
        basis,
        hv=False,
    )
    return cut_degrees(alpha, slope, axis=axis)


def hv_cut(s, z, *, axis, basis, deflection, potential, energy_scale):
    """Return alpha, kinetic energy, transverse momentum and relative energy error."""
    lo, hi = np.deg2rad([axis[0], axis[-1]])
    s = np.asarray(s, dtype=float)
    z = np.asarray(z, dtype=float)
    p2 = z * z - potential
    # Near grazing emission, the square root amplifies cancellation in p².
    # Test the detector edges in squared momentum instead. At an edge with
    # direction cosines (u, v, w), k = s / u and p² = (k w)².
    for edge in (lo, hi):
        eta = math.hypot(edge, deflection)
        sinc = math.sin(eta) / eta if eta else 1.0
        direction = (math.cos(eta), edge * sinc, deflection * sinc)
        u, _, w = basis @ direction[: basis.shape[1]]
        if abs(w) < abs(u):
            k_edge = s / u
            expected = (k_edge * w) ** 2
            tol = 8 * _EPS * (k_edge**2 + abs(potential))
            p2 = np.where((k_edge > 0) & (np.abs(p2 - expected) <= tol), expected, p2)
    p = np.sqrt(np.maximum(p2, 0.0))
    valid = (z >= 0) & (p2 >= -32 * _EPS * max(1.0, abs(potential)))
    if deflection == 0.0:
        # Linear projection of X = k cos(alpha), Y = k sin(alpha).
        (a, b), (c, d), (e, f) = basis[:, :2]
        det = a * f - b * e
        if (
            abs(det) < 1e-12
            or hi - lo > np.pi
            or min(e * np.cos(t) + f * np.sin(t) for t in (lo, hi, (lo + hi) / 2))
            < -1e-12
        ):
            raise ValueError(
                "The photon-energy cut has a singular projection or crosses the "
                "emission horizon. Check the measured angles and offsets."
            )
        x = (f * s - b * p) / det
        y = (a * p - e * s) / det
        alpha = np.arctan2(y, x)
        alpha += 2 * np.pi * np.rint(((lo + hi) / 2 - alpha) / (2 * np.pi))
        k2 = x * x + y * y
        scale = np.where(k2 > 0, np.sqrt(k2), 1.0)
        w = p / scale
        degrees = cut_degrees(alpha, w * det, axis=axis)
        error = _energy_roundoff(
            w, (b * x - a * y) / scale, (f * x - e * y) / scale, det
        )
        other = c * x + d * y
    else:
        length = np.hypot(s, p)
        scale = np.where(length > 0, length, 1.0)
        alpha, slope, error = _angles(
            s / scale, p / scale, deflection, (lo, hi), basis, hv=True
        )
        degrees = cut_degrees(alpha, slope, axis=axis)
        eta = np.hypot(alpha, deflection)
        sinc = np.sinc(eta / np.pi)
        cos = np.cos(eta)
        u, v, w = (
            c0 * cos + (ca * alpha + cb * deflection) * sinc for c0, ca, cb in basis
        )
        k = length / np.hypot(u, w)
        k2 = k * k
        other = k * v
        valid = (
            valid & (w >= -1e-12) & (np.hypot(k * u - s, k * w - p) <= 1e-12 * scale)
        )

    valid = valid & (k2 > 0)
    # For Type1 and Type2, keep the transverse momentum beyond the measured
    # angles so hv_to_kz can evaluate the constant-photon-energy curve there.
    # Intensity remains undefined outside the detector. Deflector coordinates
    # are defined only on the measured branch.
    if basis.shape[1] == 3:
        valid = valid & (degrees >= axis[0]) & (degrees <= axis[-1])
    return (
        degrees,
        np.where(valid, k2 * energy_scale, np.nan),
        other,
        np.broadcast_to(error, degrees.shape),
    )
