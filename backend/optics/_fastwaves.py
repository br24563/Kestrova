"""
Compiled sum of wavelets over a grid (Numba, optional), for
:mod:`optics.huygens`.

Wavelet j starts at the distance 1/k before the point P[:, j], on the ray
through it along the unit vector s[:, j], and has there the phase t[j] (turns)
that it would have at P. With d = r - P and q = 2 s.d + k d.d it is

    w[j] / g exp(2 pi i (t[j] + q / (1 + g) / length)),  g = sqrt(1 + k q),

which is (distance from the start, less 1/k) without loss of digits, and the
plane wave s.d for k = 0. :func:`wavelets` sums them at the points of the grid
x (columns) by y (rows) on the surface with the curvature c that touches the
plane z = 0 at the origin.

Along a row the phase is almost a quadratic of the column number. It is
calculated at three points of every run of columns and stepped between them by
complex products. The runs are short enough for what the quadratic leaves out
to be below 3e-5 turns.

Each row is summed by one thread, over the wavelets in a fixed order, so the
result is the same bit for bit in every call and on any number of threads. Without Numba NumPy
does the same steps, several times slower and equal to round-off.
"""

from __future__ import annotations

import math
import os
import sys

import numpy as np

from ._fasttrace import _LOCK, AVAILABLE, numba

#: Wavelets taken together: they fit in the processor's first cache. A multiple
#: of the kernel's eight partial sums.
_BLOCK = 512

_CACHE = not getattr(sys, "frozen", False) or (
    os.path.isfile(os.path.abspath(__file__))
    and bool(os.environ.get("NUMBA_CACHE_DIR"))
)


def _phase_impl(px, py, pz, sx, sy, sz, k, x, y, z):
    """(path from P, 1 / g) of a wavelet at the point (x, y, z)."""
    dx, dy, dz = x - px, y - py, z - pz
    q = 2.0 * (sx * dx + sy * dy + sz * dz) + k * (dx * dx + dy * dy + dz * dz)
    g = math.sqrt(1.0 + k * q)
    return q / (1.0 + g), 1.0 / g


def _sag_impl(c, x, y):
    r2 = x * x + y * y
    return c * r2 / (1.0 + math.sqrt(max(1.0 - c * c * r2, 0.0)))


def _sum_impl(P, s, t, w, k, length, x, y, c, run, out_r, out_i):
    n, cols = t.shape[0], x.shape[0]
    pitch = x[1] - x[0] if cols > 1 else 0.0
    tau = 2.0 * math.pi
    for row in numba.prange(y.shape[0]):
        ar, ai, sr, si = np.empty(_BLOCK), np.empty(_BLOCK), np.empty(_BLOCK), np.empty(_BLOCK)  # fmt: skip
        qr, qi = np.empty(_BLOCK), np.empty(_BLOCK)
        v = y[row]
        for start in range(0, n, _BLOCK):
            count = min(_BLOCK, n - start)
            for first in range(0, cols, run):
                last = min(first + run, cols)
                h = 0.5 * (last - 1 - first)  # steps to the run's middle
                x0 = x[first]
                x1, x2 = x0 + h * pitch, x0 + 2.0 * h * pitch
                z0, z1, z2 = _sag(c, x0, v), _sag(c, x1, v), _sag(c, x2, v)
                for j in range(count):
                    i = start + j
                    px, py, pz = P[0, i], P[1, i], P[2, i]
                    sx, sy, sz = s[0, i], s[1, i], s[2, i]
                    f0, g0 = _phase(px, py, pz, sx, sy, sz, k, x0, v, z0)
                    f1, g1 = _phase(px, py, pz, sx, sy, sz, k, x1, v, z1)
                    f2, g2 = _phase(px, py, pz, sx, sy, sz, k, x2, v, z2)
                    turn = tau * (t[i] + f0 / length)
                    bend = slope = 0.0
                    grow = 1.0
                    if h > 0:
                        bend = tau / length * (f0 - 2.0 * f1 + f2) / (2.0 * h * h)
                        slope = tau / length * (f2 - f0) / (2.0 * h) - 2.0 * h * bend
                        grow = 1.0 + (g2 / g0 - 1.0) / (2.0 * h)
                    ar[j] = w[i] * g0 * math.cos(turn)
                    ai[j] = w[i] * g0 * math.sin(turn)
                    sr[j] = grow * math.cos(slope + bend)
                    si[j] = grow * math.sin(slope + bend)
                    qr[j], qi[j] = math.cos(2.0 * bend), math.sin(2.0 * bend)
                # what is left of the block adds nothing
                full = count + (-count) % 8
                for j in range(count, full):
                    ar[j] = ai[j] = sr[j] = si[j] = qr[j] = qi[j] = 0.0
                for m in range(first, last):
                    r0 = r1 = r2 = r3 = r4 = r5 = r6 = r7 = 0.0
                    i0 = i1 = i2 = i3 = i4 = i5 = i6 = i7 = 0.0
                    for j in range(0, full, 8):
                        r0 += ar[j]
                        r1 += ar[j + 1]
                        r2 += ar[j + 2]
                        r3 += ar[j + 3]
                        r4 += ar[j + 4]
                        r5 += ar[j + 5]
                        r6 += ar[j + 6]
                        r7 += ar[j + 7]
                        i0 += ai[j]
                        i1 += ai[j + 1]
                        i2 += ai[j + 2]
                        i3 += ai[j + 3]
                        i4 += ai[j + 4]
                        i5 += ai[j + 5]
                        i6 += ai[j + 6]
                        i7 += ai[j + 7]
                    real = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7))
                    imaginary = ((i0 + i1) + (i2 + i3)) + ((i4 + i5) + (i6 + i7))
                    for j in range(full):
                        a = ar[j] * sr[j] - ai[j] * si[j]
                        ai[j] = ar[j] * si[j] + ai[j] * sr[j]
                        ar[j] = a
                        a = sr[j] * qr[j] - si[j] * qi[j]
                        si[j] = sr[j] * qi[j] + si[j] * qr[j]
                        sr[j] = a
                    out_r[row, m] += real
                    out_i[row, m] += imaginary


if AVAILABLE:  # pragma: no branch
    _phase = numba.njit(cache=_CACHE, inline="always")(_phase_impl)
    _sag = numba.njit(cache=_CACHE)(_sag_impl)
    # Not fastmath: with it the compiler chooses the order of the sums, and at
    # run time by where the arrays lie in memory, so that the last digits
    # changed from call to call. The eight partial sums are written out instead,
    # which vector instructions can add as they stand.
    _sum = numba.njit(parallel=True, cache=_CACHE)(_sum_impl)


def _sum_numpy(P, s, t, w, k, length, x, y, c, run) -> np.ndarray:
    """:func:`_sum_impl` in NumPy, a block of wavelets by all rows at a time."""
    out = np.zeros((len(y), len(x)), dtype=complex)
    pitch = x[1] - x[0] if len(x) > 1 else 0.0
    v = y[:, None]

    def at(place, part):
        r2 = place * place + v * v
        z = c * r2 / (1.0 + np.sqrt(np.maximum(1.0 - c * c * r2, 0.0)))
        d = (place - P[0, part], v - P[1, part], z - P[2, part])
        q = 2.0 * sum(s[i, part] * d[i] for i in range(3))
        q = q + k * sum(e * e for e in d)
        g = np.sqrt(1.0 + k * q)
        return q / (1.0 + g) / length, 1.0 / g

    for start in range(0, len(t), _BLOCK):
        part = slice(start, start + _BLOCK)
        for first in range(0, len(x), run):
            last = min(first + run, len(x))
            h = 0.5 * (last - 1 - first)
            f0, g0 = at(x[first], part)
            wave = w[part] * g0 * np.exp(2j * math.pi * (t[part] + f0))
            if h > 0:
                f1, _ = at(x[first] + h * pitch, part)
                f2, g2 = at(x[first] + 2.0 * h * pitch, part)
                bend = 2.0 * math.pi * (f0 - 2.0 * f1 + f2) / (2.0 * h * h)
                slope = 2.0 * math.pi * (f2 - f0) / (2.0 * h) - 2.0 * h * bend
                step = (1.0 + (g2 / g0 - 1.0) / (2.0 * h)) * np.exp(1j * (slope + bend))
                change = np.exp(2j * bend)
            for m in range(first, last):
                out[:, m] += wave.sum(axis=1)
                if m + 1 < last:
                    wave *= step
                    step *= change
    return out


def _run_length(k: float, length: float, pitch: float) -> int:
    """Columns stepped from one set of phases: the cubic term they leave out,
    0.03 (half the run)^3 k^2 for a slant of 30 degrees, stays below 3e-5
    ``length``."""
    if k == 0 or pitch == 0:
        return 256
    half = (3e-5 * length / (0.03 * k * k)) ** (1.0 / 3.0)
    return int(min(max(2.0 * half / pitch, 16.0), 256.0))


def wavelets(P, s, t, w, k: float, length: float, x, y, c: float = 0.0) -> np.ndarray:
    """The sum above, complex, rows y by columns x. P and s are (3, n), t and w
    (n,); x is evenly spaced; ``length`` is the wavelength in the medium."""
    P, s, t, w, x, y = (
        np.ascontiguousarray(a, dtype=float) for a in (P, s, t, w, x, y)
    )
    run = _run_length(k, length, abs(x[1] - x[0]) if len(x) > 1 else 0.0)
    scalars = (float(k), float(length))
    if not AVAILABLE:
        return _sum_numpy(P, s, t, w, *scalars, x, y, float(c), run)
    real, imaginary = np.zeros((2, len(y), len(x)))
    with _LOCK:
        _sum(P, s, t, w, *scalars, x, y, float(c), run, real, imaginary)
    return real + 1j * imaginary


def warm_up() -> None:
    """Compile the sum, or load it from the cache."""
    one = np.ones((3, 1))
    wavelets(one, one, one[0], one[0], 0.0, 1.0, one[0], one[0])
