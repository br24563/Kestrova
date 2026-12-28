"""
Compiled real-ray trace for the common case (Numba, optional).

:func:`optics.raytrace.trace_bundle` hands a sequence here when every
surface is one of these (refracting or reflecting), an ideal lens, an
aperture stop or a dummy, in any frames (coordinate breaks included):

- a sphere or conic;
- an even or odd asphere, or a Forbes Q asphere;
- an XY polynomial or a Zernike surface;
- a toroid or cylinder;
- a diffractive surface (a radial phase on a conic or asphere);
- any of these with a figure error (``raytrace.FiguredShape``).

The kernel performs the operations of the NumPy trace, ray by ray and in
parallel: the stable small root of the conic quadratic (then Newton's
method on the full sag for aspheres and polynomials), the surface normal,
vector Snell refraction, reflection or the grating equation,
clear-aperture clipping and optical path. Only a shape the kernel does
not know (a user-supplied sag function) sends a sequence to the NumPy
trace.

Numba is optional: without it (or with the environment variable
``OPTICS_NO_NUMBA`` set) everything uses the NumPy trace.
"""

from __future__ import annotations

import importlib
import os
import sys
import threading

from typing import Any

import numpy as np

numba: Any
try:  # pragma: no cover - depends on the environment
    if os.environ.get("OPTICS_NO_NUMBA"):
        raise ImportError("disabled by OPTICS_NO_NUMBA")
    numba = importlib.import_module("numba")

    AVAILABLE = True
except ImportError:  # pragma: no cover
    numba = None
    AVAILABLE = False

_REFRACT, _REFLECT, _PLANE, _IDEAL = 0, 1, 2, 3
#: Shape kinds: a pure conic (closed-form intersection); a conic with even
#: and odd radial terms; a conic with XY polynomial terms (Zernike surfaces
#: are held as these); Forbes Qbfs and Qcon aspheres; a Y-toroid.
_CONIC, _RADIAL, _XY, _QBFS, _QCON, _TOROID = 0, 1, 2, 3, 4, 5


def supports(seq) -> bool:
    """Whether the compiled kernel can trace this sequence."""
    if not AVAILABLE:
        return False
    from .raytrace import (
        Conicoid, FiguredShape, QAsphere, XYPolynomialShape, YToroid, ZernikeShape,
    )  # fmt: skip

    shapes = (Conicoid, QAsphere, XYPolynomialShape, YToroid, ZernikeShape)
    for s in seq.surfaces:
        if s.kind in ("stop", "dummy", "ideal"):
            continue
        if s.kind not in ("refract", "reflect"):
            return False
        shape = s.shape.base if type(s.shape) is FiguredShape else s.shape
        if type(shape) not in shapes:
            return False
    return True


def _pack(seq):
    packed = getattr(seq, "_fast_pack", None)
    if packed is not None:
        return packed
    M = len(seq.surfaces)
    kind = np.empty(M, dtype=np.int64)
    c = np.zeros(M)
    k = np.zeros(M)
    origin = np.zeros((M, 3))
    rot = np.zeros((M, 3, 3))
    ident = np.zeros(M, dtype=np.bool_)
    semi = np.full(M, -1.0)
    # obscuration radius (-1 none); aperture kind 0 none, 1 rectangle,
    # 2 ellipse, with half-widths in x and y
    ap = np.zeros((M, 4))
    ap[:, 0] = -1.0
    n1 = np.zeros(M)
    n2 = np.zeros(M)
    from .raytrace import (
        FiguredShape, QAsphere, XYPolynomialShape, YToroid, _ideal_object_distances,
    )  # fmt: skip

    # ideal lenses: the focal length and the paraxial object distance
    ideal = np.full((M, 2), np.inf)
    ideal_L = _ideal_object_distances(seq)
    powered = [s for s in seq.surfaces if s.kind in ("refract", "reflect")]
    # the shapes under any figure errors, and these (all 0: none)
    shapes = {
        id(s): s.shape.base if type(s.shape) is FiguredShape else s.shape
        for s in powered
    }
    figure = np.zeros((M, 4))

    def width(get):
        return max([len(get(shapes[id(s)])) for s in powered] + [1])

    def radial_terms(shape):  # even terms, or a Q asphere's polynomial
        return getattr(shape, "even", None) or getattr(shape, "poly", ())

    # shape kind per surface, then the number of even (or Q), odd, XY and
    # phase terms; rn is the normalisation radius (a toroid's x curvature)
    skind = np.zeros(M, dtype=np.int64)
    cnt = np.zeros((M, 4), dtype=np.int64)
    even = np.zeros((M, width(radial_terms)))
    odd = np.zeros((M, width(lambda shape: getattr(shape, "odd", ()))))
    n_xy = width(lambda shape: getattr(shape, "terms", ()))
    xyij = np.zeros((M, n_xy, 2), dtype=np.int64)
    xya = np.zeros((M, n_xy))
    rn = np.ones(M)
    phases = [len(s.phase[0]) for s in powered if s.phase]
    phase = np.zeros((M, max([*phases, 1])))
    pord = np.zeros(M)
    hasph = np.zeros(M, dtype=np.bool_)
    along = np.ones(M)  # the sense of z in which the light arrives
    for j, s in enumerate(seq.surfaces):
        kind[j] = {"refract": _REFRACT, "reflect": _REFLECT, "ideal": _IDEAL}.get(
            s.kind, _PLANE
        )
        shape = shapes.get(id(s))
        if shape is not None and s.shape is not shape:
            figure[j] = s.shape.figure
        if kind[j] == _IDEAL:
            ideal[j] = s.focal_length, ideal_L.get(j, np.inf)
        elif kind[j] != _PLANE and type(shape) is YToroid:
            skind[j] = _TOROID
            c[j], k[j], rn[j] = shape.cy, shape.k, shape.cx
        elif kind[j] != _PLANE:
            c[j], k[j] = shape.c, shape.k
            if type(shape) is QAsphere:
                skind[j] = _QBFS if shape.qbfs else _QCON
                rn[j] = shape.rn
                cnt[j, 0] = len(shape.poly)
                even[j, : cnt[j, 0]] = shape.poly
            elif isinstance(shape, XYPolynomialShape):
                skind[j] = _XY
                rn[j] = shape.rn
                cnt[j, 2] = len(shape.terms)
                for m, (pi, pj, a) in enumerate(shape.terms):
                    xyij[j, m] = pi, pj
                    xya[j, m] = a
            elif shape.even or shape.odd or figure[j].any():
                # a figure error makes a sphere one of these, without terms
                skind[j] = _RADIAL
                cnt[j, 0], cnt[j, 1] = len(shape.even), len(shape.odd)
                even[j, : cnt[j, 0]] = shape.even
                odd[j, : cnt[j, 1]] = shape.odd
        if kind[j] == _REFRACT and s.phase is not None:
            coeffs, order = s.phase
            hasph[j] = True
            cnt[j, 3] = len(coeffs)
            phase[j, : cnt[j, 3]] = coeffs
            pord[j] = order
        origin[j] = s.origin
        rot[j] = s.rotation
        ident[j] = bool(np.array_equal(s.rotation, np.eye(3)))
        if s.semi_aperture is not None:
            semi[j] = s.semi_aperture
        if s.obscuration:
            ap[j, 0] = s.obscuration
        if s.aperture_xy is not None:
            shape, hx, hy = s.aperture_xy
            ap[j, 1] = 1.0 if shape == "rectangular" else 2.0
            ap[j, 2], ap[j, 3] = hx, hy
        n1[j], n2[j] = s.n_before, s.n_after
        along[j] = -s.direction if s.kind == "reflect" else s.direction
    packed = (
        kind, c, k, origin, rot, ident, semi, ap, n1, n2,
        skind, cnt, even, odd, xyij, xya, rn, phase, pord, hasph, ideal, along, figure,
    )  # fmt: skip
    try:
        seq._fast_pack = packed
    except AttributeError:  # pragma: no cover
        pass
    return packed


#: Rays times surfaces per call from which the parallel kernels are used.
#: Below it the serial ones avoid waking the threads (about 0.1 ms per call).
PARALLEL_MIN_WORK = 1500


def _shape_sag_grad_impl(sk, cj, kj, x, y, ev, od, ij, xa, rnj, cn, j):
    """Sag and its x and y derivatives for a shape that is not a pure
    conic: the operations of Conicoid._radial, QAsphere._radial,
    XYPolynomialShape and YToroid in optics.raytrace. The coefficient
    arrays hold every surface; this is surface ``j``. (A view of one row
    per call would cost an atomic reference count that all threads share.)"""
    if sk == _TOROID:
        arg = 1.0 - (1.0 + kj) * cj**2 * y * y
        root = np.sqrt(arg) if arg >= 0.0 else np.nan
        zy = cj * y * y / (1.0 + root)
        zyp = cj * y / root
        if rnj == 0.0:  # cylinder
            return zy, 0.0, zyp
        R = 1.0 / rnj
        g = (R - zy) ** 2 - x**2
        sq = np.sqrt(g) if g >= 0.0 else np.nan
        sgn = 1.0 if R > 0.0 else -1.0
        return R - sgn * sq, sgn * x / sq, sgn * (R - zy) * zyp / sq
    r2 = x * x + y * y
    arg = 1.0 - (1.0 + kj) * cj * cj * r2
    root = np.sqrt(arg) if arg >= 0.0 else np.nan
    s = cj * r2 / (1.0 + root)
    if sk == _RADIAL:
        r = np.sqrt(r2)
        ds = cj * r / root
        # Horner's rule in r^2 for the terms r^4, r^6, ... and r, r^3, ...
        P = Q = 0.0
        for m in range(cn[j, 0] - 1, -1, -1):
            P = P * r2 + ev[j, m]
            Q = Q * r2 + (2 * m + 4) * ev[j, m]
        s += r2 * r2 * P
        ds += r * r2 * Q
        P = Q = 0.0
        for m in range(cn[j, 1] - 1, -1, -1):
            P = P * r2 + od[j, m]
            Q = Q * r2 + (2 * m + 1) * od[j, m]
        s += r * P
        ds += Q
        if r > 0.0:
            return s, ds * x / r, ds * y / r
        return s, 0.0, 0.0
    if sk == _QBFS or sk == _QCON:
        r = np.sqrt(r2)
        ds = cj * r / root
        if cn[j, 0] > 0:
            xx = r2 / (rnj * rnj)
            D = 0.0
            Dp = 0.0
            for m in range(cn[j, 0] - 1, -1, -1):  # Horner, with the derivative
                Dp = Dp * xx + D
                D = D * xx + ev[j, m]
            if sk == _QBFS:
                arg0 = 1.0 - cj * cj * r2
                phi = np.sqrt(arg0) if arg0 >= 0.0 else np.nan
                w = xx * (1.0 - xx)
                s = s + w / phi * D
                ds = (
                    ds
                    + (2.0 * r / (rnj * rnj)) * ((1.0 - 2.0 * xx) * D + w * Dp) / phi
                    + w * D * cj * cj * r / (phi * phi * phi)
                )
            else:
                s = s + xx * xx * D
                ds = ds + (2.0 * r / (rnj * rnj)) * (2.0 * xx * D + xx * xx * Dp)
        if r > 0.0:
            return s, ds * x / r, ds * y / r
        return s, 0.0, 0.0
    g = cj / root
    gx, gy = g * x, g * y
    u, v = x / rnj, y / rnj
    for m in range(cn[j, 2]):
        pi, pj, a = ij[j, m, 0], ij[j, m, 1], xa[j, m]
        s += a * u**pi * v**pj
        if pi:
            gx += a * pi * u ** (pi - 1) * v**pj / rnj
        if pj:
            gy += a * pj * u**pi * v ** (pj - 1) / rnj
    return s, gx, gy


_shape_sag_grad = _shape_sag_grad_impl


def _sag_grad_impl(sk, cj, kj, x, y, ev, od, ij, xa, rnj, cn, fg, j):
    """The same with the surface's figure error, as raytrace.FiguredShape."""
    s, gx, gy = _shape_sag_grad(sk, cj, kj, x, y, ev, od, ij, xa, rnj, cn, j)
    a, b, s2, s4 = fg[j, 0], fg[j, 1], fg[j, 2], fg[j, 3]
    if a != 0.0 or b != 0.0 or s2 != 0.0 or s4 != 0.0:
        r2 = x * x + y * y
        s += a * (x * x - y * y) + 2.0 * b * x * y + r2 * (s2 + s4 * r2)
        ds = 2.0 * s2 + 4.0 * s4 * r2
        gx += 2.0 * (a * x + b * y) + ds * x
        gy += 2.0 * (b * x - a * y) + ds * y
    return s, gx, gy


_sag_grad = _sag_grad_impl


def _signed_len(ax, ay, az, bx, by, bz, travel):
    """Length from a to b, negative when b lies behind a along the travel."""
    vx, vy, vz = bx - ax, by - ay, bz - az
    n = np.sqrt(vx * vx + vy * vy + vz * vz)
    return n if vz * travel >= 0.0 else -n


def _ideal_opl_impl(hx, hy, dx, dy, dz, ox, oy, oz, f, L, travel):
    """Optical path an ideal lens adds per unit index: the operations of
    optics.raytrace._ideal_lens_opl for one ray (d in, o out)."""
    if np.isinf(L):
        inc = -(hx * dx + hy * dy)
    else:
        sc = L / abs(dz)
        px, py, pz = hx - dx * sc, hy - dy * sc, -dz * sc
        inc = _signed_len(px, py, pz, 0.0, 0.0, 0.0, travel) - _signed_len(
            px, py, pz, hx, hy, 0.0, travel
        )
    inv_lp = 1.0 / f - (0.0 if np.isinf(L) else 1.0 / L)
    if abs(inv_lp) * abs(f) < 1e-12:
        out = hx * ox + hy * oy
    else:
        sc = (1.0 / inv_lp) / abs(oz)
        qx, qy, qz = hx + ox * sc, hy + oy * sc, oz * sc
        out = _signed_len(0.0, 0.0, 0.0, qx, qy, qz, travel) - _signed_len(
            hx, hy, 0.0, qx, qy, qz, travel
        )
    return inc + out


_ideal_opl = _ideal_opl_impl

#: The bracketing fallback of optics.raytrace._intersect, step for step.
_SCAN_STEPS = 64
_BISECT_STEPS = 60
_POLISH_STEPS = 5


def _first_root_impl(
    sk, cj, kj, lx, ly, lz, ldx, ldy, ldz, ta, tb, ev, od, ij, xa, rnj, cn, fg, j
):
    """First root of z(t) - sag(t) along the ray from ta towards tb (see
    raytrace._first_root); NaN when there is none."""
    h = (tb - ta) / _SCAN_STEPS
    sg, _, _ = _sag_grad(
        sk, cj, kj, lx + ta * ldx, ly + ta * ldy, ev, od, ij, xa, rnj, cn, fg, j
    )
    fa = (lz + ta * ldz) - sg
    for k in range(1, _SCAN_STEPS + 1):
        tk = ta + k * h
        sg, _, _ = _sag_grad(
            sk, cj, kj, lx + tk * ldx, ly + tk * ldy, ev, od, ij, xa, rnj, cn, fg, j
        )
        fk = (lz + tk * ldz) - sg
        if np.isfinite(fa) and np.isfinite(fk) and (fa < 0.0) != (fk < 0.0):
            lo = ta + (k - 1) * h
            hi = tk
            flo = fa
            for _ in range(_BISECT_STEPS):
                mid = 0.5 * (lo + hi)
                sg, _, _ = _sag_grad(
                    sk, cj, kj, lx + mid * ldx, ly + mid * ldy,
                    ev, od, ij, xa, rnj, cn, fg, j,
                )  # fmt: skip
                fm = (lz + mid * ldz) - sg
                if not np.isfinite(fm):
                    return np.nan
                if (fm < 0.0) == (flo < 0.0):
                    lo = mid
                    flo = fm
                else:
                    hi = mid
            return 0.5 * (lo + hi)
        fa = fk
    return np.nan


_first_root = _first_root_impl


def _bracket_root_impl(
    sk, cj, kj, lx, ly, lz, ldx, ldy, ldz, t0, ev, od, ij, xa, rnj, cn, fg, j
):
    """First root of z(t) - sag(t) along the ray about the vertex-plane
    crossing t0, ahead of the ray's start if there is one, else behind it
    (see raytrace._bracket_root); NaN when there is none."""
    sq_, _, _ = _sag_grad(
        sk, cj, kj, lx + t0 * ldx, ly + t0 * ldy, ev, od, ij, xa, rnj, cn, fg, j
    )
    if np.isfinite(sq_) and abs(ldz) > 1e-12:
        span = (2.0 * abs(sq_) + 1e-12) / abs(ldz)
    else:
        span = abs(t0) + 1e-12
    lo, hi = t0 - span, t0 + span
    t = np.nan
    if hi > 0.0:
        t = _first_root(
            sk, cj, kj, lx, ly, lz, ldx, ldy, ldz, max(0.0, lo), hi,
            ev, od, ij, xa, rnj, cn, fg, j,
        )  # fmt: skip
    if np.isnan(t) and lo < 0.0:
        t = _first_root(
            sk, cj, kj, lx, ly, lz, ldx, ldy, ldz, min(0.0, hi), lo,
            ev, od, ij, xa, rnj, cn, fg, j,
        )  # fmt: skip
    return t


_bracket_root = _bracket_root_impl


#: The rays of raytrace._steep and their way through a surface, step for step.
_STEEP_COSINE, _STEEP_TURNED, _ALONG_PLANE = 0.01, -0.5, 1e-9
_STEEP_SCAN_STEPS = 256


def _conic_steep_root_impl(c, k, lx, ly, lz, ldx, ldy, ldz, travel):
    """raytrace._conic_steep_root."""
    m = -(lx * ldx + ly * ldy + lz * ldz)
    x, y, z = lx + m * ldx, ly + m * ldy, lz + m * ldz
    k1 = 1.0 + k
    A = c * (ldx * ldx + ldy * ldy) + c * k1 * ldz * ldz
    B = c * (x * ldx + y * ldy) + c * k1 * z * ldz - ldz
    C = c * (x * x + y * y) + c * k1 * z * z - 2.0 * z
    disc = B * B - A * C
    if not (disc >= 0.0):
        return np.nan
    s = travel * np.sqrt(disc)
    if B * s > 0.0:
        t = (-B - s) / A if A != 0.0 else np.nan
    else:
        t = C / (s - B) if s != B else np.nan
    if not np.isfinite(t):
        return np.nan
    x, y, z = x + t * ldx, y + t * ldy, z + t * ldz
    if 1.0 - c * k1 * z <= 0.0 or 1.0 - k1 * c * c * (x * x + y * y) < 0.0:
        return np.nan
    return m + t


_conic_steep_root = _conic_steep_root_impl


def _steep_polish_impl(
    sk, cj, kj, lx, ly, lz, ldx, ldy, ldz, t, travel, ev, od, ij, xa, rnj, cn, fg, j
):
    """Newton's method from t on the whole sag; NaN unless it ends on the
    surface, passing it along the travel."""
    for _ in range(30):
        if not np.isfinite(t):
            return np.nan
        sg, gx, gy = _sag_grad(
            sk, cj, kj, lx + t * ldx, ly + t * ldy, ev, od, ij, xa, rnj, cn, fg, j
        )
        df = ldz - gx * ldx - gy * ldy
        if not (abs(df) > 1e-300):
            return np.nan
        step = ((lz + t * ldz) - sg) / df
        t -= step
        if abs(step) < 1e-15:
            break
    sg, _, _ = _sag_grad(
        sk, cj, kj, lx + t * ldx, ly + t * ldy, ev, od, ij, xa, rnj, cn, fg, j
    )
    return t if abs(lz + t * ldz - sg) < 1e-9 and df * travel > 0.0 else np.nan


_steep_polish = _steep_polish_impl


def _steep_root_impl(
    sk, cj, kj, lx, ly, lz, ldx, ldy, ldz, travel, ev, od, ij, xa, rnj, cn, fg, j
):
    """raytrace._steep_root."""
    t = np.nan
    if cj != 0.0 and sk != _TOROID:
        t = _conic_steep_root(cj, kj, lx, ly, lz, ldx, ldy, ldz, travel)
    if sk == _CONIC:
        return t
    t = _steep_polish(
        sk, cj, kj, lx, ly, lz, ldx, ldy, ldz, t, travel,
        ev, od, ij, xa, rnj, cn, fg, j,
    )  # fmt: skip
    if not np.isnan(t):
        return t
    m = -(lx * ldx + ly * ldy + lz * ldz)
    qx, qy, qz = lx + m * ldx, ly + m * ldy, lz + m * ldz
    half = abs(m) + 2.0 * np.sqrt(qx * qx + qy * qy + qz * qz)
    h = 2.0 * half / _STEEP_SCAN_STEPS
    before = np.nan
    for i in range(_STEEP_SCAN_STEPS + 1):
        ti = m - half + i * h
        sg, _, _ = _sag_grad(
            sk, cj, kj, lx + ti * ldx, ly + ti * ldy, ev, od, ij, xa, rnj, cn, fg, j
        )
        after = ((lz + ti * ldz) - sg) * travel
        if before < 0.0 and after >= 0.0:
            lo, hi = ti - h, ti
            for _ in range(_BISECT_STEPS):
                mid = 0.5 * (lo + hi)
                sg, _, _ = _sag_grad(
                    sk, cj, kj, lx + mid * ldx, ly + mid * ldy,
                    ev, od, ij, xa, rnj, cn, fg, j,
                )  # fmt: skip
                if ((lz + mid * ldz) - sg) * travel < 0.0:
                    lo = mid
                else:
                    hi = mid
            t = _steep_polish(
                sk, cj, kj, lx, ly, lz, ldx, ldy, ldz, 0.5 * (lo + hi), travel,
                ev, od, ij, xa, rnj, cn, fg, j,
            )  # fmt: skip
            if not np.isnan(t):
                return t
        before = after
    return np.nan


_steep_root = _steep_root_impl


def _trace_range_impl(rays, M, p0, d0, lens, lam, n_start, img_o, img_R, clip, out):
    """Trace the rays of the range ``rays`` through the first M surfaces of a
    packed lens (see _pack), and on to the image plane (img_o, img_R), into
    the arrays ``out``."""
    (
        kind, c, k, origin, rot, ident, semi, ap, n1, n2,
        skind, cnt, even, odd, xyij, xya, rn, phase, pord, hasph, ideal, along, figure,
    ) = lens  # fmt: skip
    pts, dout, opl_out, valid, img, sopl = out
    for i in rays:
        px, py, pz = p0[i, 0], p0[i, 1], p0[i, 2]
        dx, dy, dz = d0[i, 0], d0[i, 1], d0[i, 2]
        nn = np.sqrt(dx * dx + dy * dy + dz * dz)
        dx /= nn
        dy /= nn
        dz /= nn
        wide = dz < _STEEP_COSINE
        pts[i, 0, 0] = px
        pts[i, 0, 1] = py
        pts[i, 0, 2] = pz
        opl = 0.0
        ncur = n_start
        ok_all = True
        for j in range(M):
            # to the surface's local frame
            vx, vy, vz = px - origin[j, 0], py - origin[j, 1], pz - origin[j, 2]
            if ident[j]:
                lx, ly, lz = vx, vy, vz
                ldx, ldy, ldz = dx, dy, dz
            else:
                lx = vx * rot[j, 0, 0] + vy * rot[j, 1, 0] + vz * rot[j, 2, 0]
                ly = vx * rot[j, 0, 1] + vy * rot[j, 1, 1] + vz * rot[j, 2, 1]
                lz = vx * rot[j, 0, 2] + vy * rot[j, 1, 2] + vz * rot[j, 2, 2]
                ldx = dx * rot[j, 0, 0] + dy * rot[j, 1, 0] + dz * rot[j, 2, 0]
                ldy = dx * rot[j, 0, 1] + dy * rot[j, 1, 1] + dz * rot[j, 2, 1]
                ldz = dx * rot[j, 0, 2] + dy * rot[j, 1, 2] + dz * rot[j, 2, 2]
            # intersection
            t0 = -lz / ldz if ldz != 0.0 else np.inf
            ok = np.isfinite(t0)
            qx, qy, qz = lx + t0 * ldx, ly + t0 * ldy, lz + t0 * ldz
            cj, kj = c[j], k[j]
            sk = skind[j]
            gxs, gys = 0.0, 0.0
            cz = ldz * along[j]
            if kind[j] >= _PLANE or (sk == _CONIC and cj == 0.0):
                t = t0
                hx, hy, hz = qx, qy, qz
                if wide and cz <= _ALONG_PLANE:
                    ok = False
            elif cz < _STEEP_COSINE and (wide or cz > _STEEP_TURNED):
                t = _steep_root(
                    sk, cj, kj, lx, ly, lz, ldx, ldy, ldz, along[j],
                    even, odd, xyij, xya, rn[j], cnt, figure, j,
                )  # fmt: skip
                hx, hy, hz = lx + t * ldx, ly + t * ldy, lz + t * ldz
                ok = np.isfinite(t)
                if ok and sk != _CONIC:
                    _, gxs, gys = _sag_grad(
                        sk, cj, kj, hx, hy,
                        even, odd, xyij, xya, rn[j], cnt, figure, j,
                    )  # fmt: skip
            elif sk != _CONIC:
                # start on the base conic, then Newton's method on the sag
                dt = 0.0
                if cj != 0.0 and sk != _TOROID:
                    A = cj * (ldx * ldx + ldy * ldy) + cj * (1.0 + kj) * ldz * ldz
                    B = 2.0 * (cj * (qx * ldx + qy * ldy) - ldz)
                    C = cj * (qx * qx + qy * qy)
                    disc = B * B - 4.0 * A * C
                    if not (disc >= 0.0):
                        ok = False
                    sq = np.sqrt(disc) if disc >= 0.0 else 0.0
                    denom = B + (sq if B >= 0.0 else -sq)
                    dt = -2.0 * C / denom if abs(denom) > 0.0 else 0.0
                t = t0 + dt
                step = 0.0
                for _ in range(30):
                    sg, gxs, gys = _sag_grad(
                        sk, cj, kj, lx + t * ldx, ly + t * ldy,
                        even, odd, xyij, xya, rn[j], cnt, figure, j,
                    )  # fmt: skip
                    df = ldz - gxs * ldx - gys * ldy
                    step = (lz + t * ldz - sg) / df if abs(df) > 1e-300 else 0.0
                    if not np.isfinite(step):
                        step = 0.0
                    t -= step
                    if abs(step) < 1e-15:
                        break
                hx, hy, hz = lx + t * ldx, ly + t * ldy, lz + t * ldz
                sg, gxs, gys = _sag_grad(
                    sk, cj, kj, hx, hy,
                    even, odd, xyij, xya, rn[j], cnt, figure, j,
                )  # fmt: skip
                if not (np.isfinite(sg) and abs(hz - sg) < 1e-9):
                    ok = False
                if (not ok or abs(step) >= 1e-15) and np.isfinite(t0):
                    # Newton did not converge: bracket the first crossing
                    tb = _bracket_root(
                        sk, cj, kj, lx, ly, lz, ldx, ldy, ldz, t0,
                        even, odd, xyij, xya, rn[j], cnt, figure, j,
                    )  # fmt: skip
                    for _ in range(_POLISH_STEPS):  # Newton from the bracket
                        if not np.isfinite(tb):
                            break
                        sb, gbx, gby = _sag_grad(
                            sk, cj, kj, lx + tb * ldx, ly + tb * ldy,
                            even, odd, xyij, xya, rn[j], cnt, figure, j,
                        )  # fmt: skip
                        dfb = ldz - gbx * ldx - gby * ldy
                        fb = (lz + tb * ldz) - sb
                        if not (np.isfinite(fb) and abs(dfb) > 1e-300):
                            break
                        tb -= fb / dfb
                        if abs(fb / dfb) < 1e-15:
                            break
                    if np.isfinite(tb):
                        bx, by, bz = lx + tb * ldx, ly + tb * ldy, lz + tb * ldz
                        sb, gbx, gby = _sag_grad(
                            sk, cj, kj, bx, by,
                            even, odd, xyij, xya, rn[j], cnt, figure, j,
                        )  # fmt: skip
                        if np.isfinite(sb) and abs(bz - sb) < 1e-9:
                            t, hx, hy, hz, gxs, gys = tb, bx, by, bz, gbx, gby
                            ok = True
            else:
                A = cj * (ldx * ldx + ldy * ldy) + cj * (1.0 + kj) * ldz * ldz
                B = 2.0 * (cj * (qx * ldx + qy * ldy) - ldz)
                C = cj * (qx * qx + qy * qy)
                disc = B * B - 4.0 * A * C
                if not (disc >= 0.0):
                    ok = False
                sq = np.sqrt(disc) if disc >= 0.0 else 0.0
                denom = B + (sq if B >= 0.0 else -sq)
                dt = -2.0 * C / denom if abs(denom) > 0.0 else 0.0
                t = t0 + dt
                hx, hy, hz = qx + dt * ldx, qy + dt * ldy, qz + dt * ldz
                r2 = hx * hx + hy * hy
                if not (1.0 - (1.0 + kj) * cj * cj * r2 >= 0.0) or not np.isfinite(t):
                    ok = False
            # t is negative where the surface lies behind the last one
            if not np.isfinite(t):
                ok = False
            if not ok:
                ok_all = False
                hx, hy, hz = lx, ly, lz
                t = 0.0
            opl += ncur * t
            if clip:
                rr = np.sqrt(hx * hx + hy * hy)
                if semi[j] >= 0.0 and rr > semi[j] * (1 + 1e-9) + 1e-12:
                    ok_all = False
                if ap[j, 0] > 0.0 and rr < ap[j, 0] * (1 - 1e-9):
                    ok_all = False
                if ap[j, 1] == 1.0:
                    if abs(hx) > ap[j, 2] * (1 + 1e-9) or abs(hy) > ap[j, 3] * (
                        1 + 1e-9
                    ):
                        ok_all = False
                elif ap[j, 1] == 2.0:
                    ex, ey = hx / ap[j, 2], hy / ap[j, 3]
                    if ex * ex + ey * ey > (1 + 1e-9) ** 2:
                        ok_all = False
            # direction change
            if kind[j] == _IDEAL:
                fj = ideal[j, 0]
                if np.isfinite(fj):
                    travel = 1.0 if ldz > 0.0 else (-1.0 if ldz < 0.0 else 0.0)
                    az = abs(ldz)
                    ox = ldx / az - hx / fj
                    oy = ldy / az - hy / fj
                    nl = np.sqrt(ox * ox + oy * oy + travel * travel)
                    ox /= nl
                    oy /= nl
                    oz = travel / nl
                    opl += ncur * _ideal_opl(
                        hx, hy, ldx, ldy, ldz, ox, oy, oz, fj, ideal[j, 1], travel
                    )
                    ldx, ldy, ldz = ox, oy, oz
            elif kind[j] != _PLANE:
                if sk == _CONIC:
                    nx = -cj * hx
                    ny = -cj * hy
                    nz = 1.0 - cj * (1.0 + kj) * hz
                else:
                    nx, ny, nz = -gxs, -gys, 1.0
                nl = np.sqrt(nx * nx + ny * ny + nz * nz)
                nx /= nl
                ny /= nl
                nz /= nl
                cos_i = ldx * nx + ldy * ny + ldz * nz
                if kind[j] == _REFLECT:
                    ldx -= 2.0 * cos_i * nx
                    ldy -= 2.0 * cos_i * ny
                    ldz -= 2.0 * cos_i * nz
                elif hasph[j]:
                    # the phase adds (m lambda / 2 pi) grad(phi) to the
                    # tangential component of n d
                    rr = np.sqrt(hx * hx + hy * hy)
                    gm = pord[j] * lam / (2.0 * np.pi)
                    dphi = 0.0
                    for m in range(cnt[j, 3]):
                        pw = 2 * (m + 1)
                        dphi += pw * phase[j, m] * rr ** (pw - 1)
                        opl += gm * phase[j, m] * rr**pw
                    pgx, pgy = 0.0, 0.0
                    if rr > 0.0:
                        pgx, pgy = dphi * hx / rr, dphi * hy / rr
                    if cos_i < 0.0:
                        nx, ny, nz = -nx, -ny, -nz
                    kx = n1[j] * ldx + gm * pgx
                    ky = n1[j] * ldy + gm * pgy
                    kz = n1[j] * ldz
                    kn = kx * nx + ky * ny + kz * nz
                    kx -= kn * nx
                    ky -= kn * ny
                    kz -= kn * nz
                    kn2 = n2[j] * n2[j] - (kx * kx + ky * ky + kz * kz)
                    if not (kn2 >= 0.0):
                        ok_all = False
                    kq = np.sqrt(kn2) if kn2 > 0.0 else 0.0
                    ldx = (kx + kq * nx) / n2[j]
                    ldy = (ky + kq * ny) / n2[j]
                    ldz = (kz + kq * nz) / n2[j]
                    ncur = n2[j]
                else:
                    if cos_i < 0.0:
                        nx, ny, nz = -nx, -ny, -nz
                        cos_i = -cos_i
                    mu = n1[j] / n2[j]
                    rad = 1.0 - mu * mu * (1.0 - cos_i * cos_i)
                    if not (rad >= 0.0):
                        ok_all = False
                    cos_t = np.sqrt(rad) if rad > 0.0 else 0.0
                    f = cos_t - mu * cos_i
                    ldx = mu * ldx + f * nx
                    ldy = mu * ldy + f * ny
                    ldz = mu * ldz + f * nz
                    ncur = n2[j]
            # back to the global frame
            if ident[j]:
                px, py, pz = hx + origin[j, 0], hy + origin[j, 1], hz + origin[j, 2]
                dx, dy, dz = ldx, ldy, ldz
            else:
                px = (
                    hx * rot[j, 0, 0]
                    + hy * rot[j, 0, 1]
                    + hz * rot[j, 0, 2]
                    + origin[j, 0]
                )
                py = (
                    hx * rot[j, 1, 0]
                    + hy * rot[j, 1, 1]
                    + hz * rot[j, 1, 2]
                    + origin[j, 1]
                )
                pz = (
                    hx * rot[j, 2, 0]
                    + hy * rot[j, 2, 1]
                    + hz * rot[j, 2, 2]
                    + origin[j, 2]
                )
                dx = ldx * rot[j, 0, 0] + ldy * rot[j, 0, 1] + ldz * rot[j, 0, 2]
                dy = ldx * rot[j, 1, 0] + ldy * rot[j, 1, 1] + ldz * rot[j, 1, 2]
                dz = ldx * rot[j, 2, 0] + ldy * rot[j, 2, 1] + ldz * rot[j, 2, 2]
            nn = np.sqrt(dx * dx + dy * dy + dz * dz)
            dx /= nn
            dy /= nn
            dz /= nn
            pts[i, j + 1, 0] = px
            pts[i, j + 1, 1] = py
            pts[i, j + 1, 2] = pz
            sopl[i, j] = opl
            if kind[j] != _REFRACT:
                ncur = n2[j]
        # image plane
        vx, vy, vz = px - img_o[0], py - img_o[1], pz - img_o[2]
        lx = vx * img_R[0, 0] + vy * img_R[1, 0] + vz * img_R[2, 0]
        ly = vx * img_R[0, 1] + vy * img_R[1, 1] + vz * img_R[2, 1]
        lz = vx * img_R[0, 2] + vy * img_R[1, 2] + vz * img_R[2, 2]
        ldx = dx * img_R[0, 0] + dy * img_R[1, 0] + dz * img_R[2, 0]
        ldy = dx * img_R[0, 1] + dy * img_R[1, 1] + dz * img_R[2, 1]
        ldz = dx * img_R[0, 2] + dy * img_R[1, 2] + dz * img_R[2, 2]
        t = -lz / ldz if ldz != 0.0 else np.inf
        if not np.isfinite(t):
            ok_all = False
            t = 0.0
        ix, iy, iz = lx + t * ldx, ly + t * ldy, lz + t * ldz
        opl += ncur * t
        gx = ix * img_R[0, 0] + iy * img_R[0, 1] + iz * img_R[0, 2] + img_o[0]
        gy = ix * img_R[1, 0] + iy * img_R[1, 1] + iz * img_R[1, 2] + img_o[1]
        gz = ix * img_R[2, 0] + iy * img_R[2, 1] + iz * img_R[2, 2] + img_o[2]
        img[i, 0], img[i, 1], img[i, 2] = gx, gy, gz
        pts[i, M + 1, 0], pts[i, M + 1, 1], pts[i, M + 1, 2] = gx, gy, gz
        sopl[i, M] = opl
        opl_out[i] = opl
        dout[i, 0], dout[i, 1], dout[i, 2] = dx, dy, dz
        valid[i] = ok_all


_trace_range = _trace_range_impl


def _outputs_impl(N, M):
    """Arrays for the points, directions, path, validity, image points and
    path at each surface of N rays through M surfaces."""
    return (
        np.zeros((N, M + 2, 3)),
        np.zeros((N, 3)),
        np.zeros(N),
        np.ones(N, dtype=np.bool_),
        np.zeros((N, 3)),
        np.zeros((N, M + 1)),
    )


_outputs = _outputs_impl


def _serial_impl(p0, d0, lens, lam, n_start, img_o, img_R, clip):
    N, M = p0.shape[0], lens[0].shape[0]
    out = _outputs(N, M)
    _trace_range(range(0, N, 1), M, p0, d0, lens, lam, n_start, img_o, img_R, clip, out)
    return out


#: Tasks a parallel kernel splits its rays into. Task t takes every
#: _TASKS-th ray from ray t, so that a field with costlier rays is shared.
_TASKS = 64


# The parallel kernels are functions of their own, not the serial ones
# compiled with parallel=True: Numba's on-disk cache tells functions apart by
# name, not by options, and would load whichever was compiled first for both.
def _parallel_impl(p0, d0, lens, lam, n_start, img_o, img_R, clip):
    N, M = p0.shape[0], lens[0].shape[0]
    out = _outputs(N, M)
    for t in numba.prange(_TASKS):
        _trace_range(
            range(t, N, _TASKS), M,
            p0, d0, lens, lam, n_start, img_o, img_R, clip, out,
        )  # fmt: skip
    return out


#: When Newton's method strays, as in raytrace._newton_aim.
_STRAY_RATIO = 0.5
_STRAY_FLOOR = 1e3


def _aim_range_impl(
    rays, lens, lam, n_start, M, stop_o, stop_R, infinite, frames, which,
    tx, ty, h, tol, side, iterations, a, b, conv,
):  # fmt: skip
    """The Newton iteration of raytrace._newton_aim for the rays of the range
    ``rays``, step for step."""
    p, d = np.zeros((3, 3)), np.zeros((3, 3))
    out = _outputs(3, M)
    pts, valid = out[0], out[3]
    x, y = np.zeros(3), np.zeros(3)
    for i in rays:
        f = which[i]
        last = np.inf
        for _ in range(iterations):
            # the ray and its offsets in a and in b
            for m in range(3):
                u = a[i] + h if m == 1 else a[i]
                v = b[i] + h if m == 2 else b[i]
                for q in range(3):
                    o, e1, e2 = frames[f, 0, q], frames[f, 1, q], frames[f, 2, q]
                    if infinite:
                        p[m, q] = o + u * e1 + v * e2
                        d[m, q] = frames[f, 3, q]
                    else:
                        p[m, q] = o
                        d[m, q] = u * e1 + v * e2 + frames[f, 3, q]
            _trace_range(
                range(0, 3, 1), M, p, d, lens, lam, n_start, stop_o, stop_R, False, out
            )
            for m in range(3):
                x[m] = y[m] = 0.0
                for q in range(3):
                    r = pts[m, M, q] - stop_o[q]
                    x[m] += r * stop_R[q, 0]
                    y[m] += r * stop_R[q, 1]
            ex, ey = x[0] - tx[i], y[0] - ty[i]
            miss = np.hypot(ex, ey)
            J11, J21 = (x[1] - x[0]) / h, (y[1] - y[0]) / h
            J12, J22 = (x[2] - x[0]) / h, (y[2] - y[0]) / h
            det = J11 * J22 - J12 * J21
            known = valid[1] and valid[2]
            turned = known and det * side < 0.0
            conv[i] = valid[0] and miss < tol[f] and not turned
            slow = miss > _STRAY_RATIO * last and miss > _STRAY_FLOOR * tol[f]
            if not conv[i] and (not valid[0] or not known or turned or slow):
                break
            last = miss
            if abs(det) > 0.0 and known:
                da = (J22 * ex - J12 * ey) / det
                db = (-J21 * ex + J11 * ey) / det
                if np.isfinite(da) and np.isfinite(db):
                    a[i] -= da
                    b[i] -= db
            if conv[i]:
                break


_aim_range = _aim_range_impl


def _aim_serial_impl(
    lens, lam, n_start, M, stop_o, stop_R, infinite, frames, which,
    tx, ty, h, tol, side, iterations, a, b, conv,
):  # fmt: skip
    _aim_range(
        range(0, a.shape[0], 1), lens, lam, n_start, M, stop_o, stop_R, infinite,
        frames, which, tx, ty, h, tol, side, iterations, a, b, conv,
    )  # fmt: skip


def _aim_parallel_impl(
    lens, lam, n_start, M, stop_o, stop_R, infinite, frames, which,
    tx, ty, h, tol, side, iterations, a, b, conv,
):  # fmt: skip
    for t in numba.prange(_TASKS):
        _aim_range(
            range(t, a.shape[0], _TASKS), lens, lam, n_start, M, stop_o, stop_R,
            infinite, frames, which, tx, ty, h, tol, side, iterations, a, b, conv,
        )  # fmt: skip


#: Numba's on-disk cache is keyed on this source file. A frozen
#: (PyInstaller) build ships the file next to its bytecode for that, and
#: caches in NUMBA_CACHE_DIR (the server sets it to the user's data folder,
#: since the install folder may not be writable); without either it
#: compiles at first use instead.
_CACHE = not getattr(sys, "frozen", False) or (
    os.path.isfile(os.path.abspath(__file__))
    and bool(os.environ.get("NUMBA_CACHE_DIR"))
)

#: One caller at a time: the kernels hold the GIL anyway (no nogil), and
#: concurrent calls from several Python threads abort the process on macOS.
_LOCK = threading.Lock()

if AVAILABLE:  # pragma: no branch
    # error_model "numpy": a division by zero gives inf or nan, as in the
    # NumPy trace, where the kernel does not guard it
    # inline: as a call within _sag_grad it made the trace of aspheres a third
    # slower in the parallel kernels and half as fast in the serial ones
    _shape_sag_grad = numba.njit(cache=_CACHE, error_model="numpy", inline="always")(
        _shape_sag_grad_impl
    )
    _sag_grad = numba.njit(cache=_CACHE, error_model="numpy")(_sag_grad_impl)
    _first_root = numba.njit(cache=_CACHE, error_model="numpy")(_first_root_impl)
    _bracket_root = numba.njit(cache=_CACHE, error_model="numpy")(_bracket_root_impl)
    _conic_steep_root = numba.njit(cache=_CACHE, error_model="numpy")(
        _conic_steep_root_impl
    )
    _steep_polish = numba.njit(cache=_CACHE, error_model="numpy")(_steep_polish_impl)
    _steep_root = numba.njit(cache=_CACHE, error_model="numpy")(_steep_root_impl)
    _signed_len = numba.njit(cache=_CACHE, error_model="numpy")(_signed_len)
    _ideal_opl = numba.njit(cache=_CACHE, error_model="numpy")(_ideal_opl_impl)
    _outputs = numba.njit(cache=_CACHE)(_outputs_impl)
    _trace_range = numba.njit(cache=_CACHE, error_model="numpy")(_trace_range_impl)
    _kernel_serial = numba.njit(cache=_CACHE)(_serial_impl)
    _kernel_parallel = numba.njit(parallel=True, cache=_CACHE)(_parallel_impl)
    _aim_range = numba.njit(cache=_CACHE, error_model="numpy")(_aim_range_impl)
    _aim_serial = numba.njit(cache=_CACHE)(_aim_serial_impl)
    _aim_parallel = numba.njit(parallel=True, cache=_CACHE)(_aim_parallel_impl)


def trace(seq, p0, d0, clip: bool):
    """(points, directions, opl, valid, image, n_image, surface_opl)."""
    p0 = np.ascontiguousarray(p0, dtype=float)
    d0 = np.ascontiguousarray(d0, dtype=float)
    large = len(p0) * len(seq.surfaces) >= PARALLEL_MIN_WORK
    kernel = _kernel_parallel if large else _kernel_serial
    with _LOCK:
        pts, d, opl, valid, img, sopl = kernel(
            p0,
            d0,
            _pack(seq),
            float(seq.wavelength),
            float(seq.surfaces[0].n_before),
            np.ascontiguousarray(seq.image_origin, dtype=float),
            np.ascontiguousarray(seq.image_rotation, dtype=float),
            bool(clip),
        )
    n_cur = seq.surfaces[0].n_before
    for s in seq.surfaces:
        n_cur = s.n_after
    return pts, d, opl, valid, img, n_cur, sopl


def aim(seq, infinite, frames, which, tx, ty, h, tol, side, iterations, a, b):
    """raytrace._newton_aim, compiled: improves a and b in place and returns
    which rays converged."""
    conv = np.zeros(len(a), dtype=np.bool_)
    stop = seq.surfaces[seq.stop_index]
    # each of the three or so iterations traces three rays
    large = 9 * len(a) * (seq.stop_index + 1) >= PARALLEL_MIN_WORK
    with _LOCK:
        (_aim_parallel if large else _aim_serial)(
            _pack(seq),
            float(seq.wavelength),
            float(seq.surfaces[0].n_before),
            seq.stop_index + 1,
            np.ascontiguousarray(stop.origin, dtype=float),
            np.ascontiguousarray(stop.rotation, dtype=float),
            bool(infinite), frames, which, tx, ty, float(h), tol,
            float(side), int(iterations), a, b, conv,
        )  # fmt: skip
    return conv


def use_one_thread() -> None:
    """Trace on one thread in this process (one of several sharing the cores)."""
    if AVAILABLE:
        numba.set_num_threads(1)


def warm_up() -> None:
    """Compile (or load from the cache) the kernels with a small trace, so
    the first analysis does not wait for them. Safe to call from a thread."""
    if not AVAILABLE:
        return
    from . import raytrace as rt
    from .lens_data import LensData, LensSurface, to_system

    lens = LensData(
        surfaces=[
            LensSurface(
                radius=0.05,
                thickness=0.004,
                material="N-BK7",
                semi_diameter=0.005,
                is_stop=True,
            ),
            LensSurface(radius=-0.05, thickness=0.05, semi_diameter=0.005),
        ],
        wavelengths=[587.6e-9],
    )
    system = to_system(lens)
    seq = rt.build_sequence(system)
    fo = rt.first_order(system, seq=seq)
    if not supports(seq):
        return
    for n in (4, PARALLEL_MIN_WORK):
        p0 = np.zeros((n, 3))
        p0[:, 1] = np.linspace(0.0, 0.004, n)
        p0[:, 2] = -0.01
        d0 = np.zeros((n, 3))
        d0[:, 2] = 1.0
        trace(seq, p0, d0, True)
        rt.aim_rays(seq, fo, 0.0, 0.0, np.zeros(n), np.zeros(n))
