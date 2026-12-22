"""
Compiled real-ray trace for the common case (Numba, optional).

:func:`optics.raytrace.trace_bundle` hands a sequence here when every
surface is one of these (refracting or reflecting), an ideal lens, an
aperture stop or a dummy, in any frames (coordinate breaks included):

- a sphere or conic;
- an even or odd asphere, or a Forbes Q asphere;
- an XY polynomial or a Zernike surface;
- a toroid or cylinder;
- a diffractive surface (a radial phase on a conic or asphere).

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
        Conicoid, QAsphere, XYPolynomialShape, YToroid, ZernikeShape,
    )  # fmt: skip

    shapes = (Conicoid, QAsphere, XYPolynomialShape, YToroid, ZernikeShape)
    for s in seq.surfaces:
        if s.kind in ("stop", "dummy", "ideal"):
            continue
        if s.kind not in ("refract", "reflect"):
            return False
        if type(s.shape) not in shapes:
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
        QAsphere, XYPolynomialShape, YToroid, _ideal_object_distances,
    )  # fmt: skip

    # ideal lenses: the focal length and the paraxial object distance
    ideal = np.full((M, 2), np.inf)
    ideal_L = _ideal_object_distances(seq)
    powered = [s for s in seq.surfaces if s.kind in ("refract", "reflect")]

    def width(get):
        return max([len(get(s)) for s in powered] + [1])

    def radial_terms(s):  # even terms, or a Q asphere's polynomial
        return getattr(s.shape, "even", None) or getattr(s.shape, "poly", ())

    # shape kind per surface, then the number of even (or Q), odd, XY and
    # phase terms; rn is the normalisation radius (a toroid's x curvature)
    skind = np.zeros(M, dtype=np.int64)
    cnt = np.zeros((M, 4), dtype=np.int64)
    even = np.zeros((M, width(radial_terms)))
    odd = np.zeros((M, width(lambda s: getattr(s.shape, "odd", ()))))
    n_xy = width(lambda s: getattr(s.shape, "terms", ()))
    xyij = np.zeros((M, n_xy, 2), dtype=np.int64)
    xya = np.zeros((M, n_xy))
    rn = np.ones(M)
    phase = np.zeros((M, width(lambda s: s.phase[0] if s.phase else ())))
    pord = np.zeros(M)
    hasph = np.zeros(M, dtype=np.bool_)
    for j, s in enumerate(seq.surfaces):
        kind[j] = {"refract": _REFRACT, "reflect": _REFLECT, "ideal": _IDEAL}.get(
            s.kind, _PLANE
        )
        if kind[j] == _IDEAL:
            ideal[j] = s.focal_length, ideal_L.get(j, np.inf)
        elif kind[j] != _PLANE and type(s.shape) is YToroid:
            skind[j] = _TOROID
            c[j], k[j], rn[j] = s.shape.cy, s.shape.k, s.shape.cx
        elif kind[j] != _PLANE:
            c[j], k[j] = s.shape.c, s.shape.k
            if type(s.shape) is QAsphere:
                skind[j] = _QBFS if s.shape.qbfs else _QCON
                rn[j] = s.shape.rn
                cnt[j, 0] = len(s.shape.poly)
                even[j, : cnt[j, 0]] = s.shape.poly
            elif isinstance(s.shape, XYPolynomialShape):
                skind[j] = _XY
                rn[j] = s.shape.rn
                cnt[j, 2] = len(s.shape.terms)
                for m, (pi, pj, a) in enumerate(s.shape.terms):
                    xyij[j, m] = pi, pj
                    xya[j, m] = a
            elif s.shape.even or s.shape.odd:
                skind[j] = _RADIAL
                cnt[j, 0], cnt[j, 1] = len(s.shape.even), len(s.shape.odd)
                even[j, : cnt[j, 0]] = s.shape.even
                odd[j, : cnt[j, 1]] = s.shape.odd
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
    packed = (
        kind, c, k, origin, rot, ident, semi, ap, n1, n2,
        skind, cnt, even, odd, xyij, xya, rn, phase, pord, hasph, ideal,
    )  # fmt: skip
    try:
        seq._fast_pack = packed
    except AttributeError:  # pragma: no cover
        pass
    return packed


#: Rays per call above which the parallel kernel is used. Below it the
#: serial kernel avoids waking the threads (about 0.1 ms per call), which
#: dominates small traces such as ray aiming and optimizer merits.
PARALLEL_MIN_RAYS = 512


def _sag_grad_impl(sk, cj, kj, x, y, ev, od, ij, xa, rnj, cn, j):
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
        for m in range(cn[j, 0]):
            p = 2 * m + 4
            s += ev[j, m] * r**p
            ds += p * ev[j, m] * r ** (p - 1)
        for m in range(cn[j, 1]):
            p = 2 * m + 1
            s += od[j, m] * r**p
            ds += p * od[j, m] * r ** (p - 1)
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


def _bracket_root_impl(
    sk, cj, kj, lx, ly, lz, ldx, ldy, ldz, t0, ev, od, ij, xa, rnj, cn, j
):
    """First root of z(t) - sag(t) along the ray about the vertex-plane
    crossing t0 (see raytrace._bracket_root); NaN when there is none."""
    sq_, _, _ = _sag_grad(
        sk, cj, kj, lx + t0 * ldx, ly + t0 * ldy, ev, od, ij, xa, rnj, cn, j
    )
    if np.isfinite(sq_) and abs(ldz) > 1e-12:
        span = (2.0 * abs(sq_) + 1e-12) / abs(ldz)
    else:
        span = abs(t0) + 1e-12
    ta = max(0.0, t0 - span)
    h = (t0 + span - ta) / _SCAN_STEPS
    sg, _, _ = _sag_grad(
        sk, cj, kj, lx + ta * ldx, ly + ta * ldy, ev, od, ij, xa, rnj, cn, j
    )
    fa = (lz + ta * ldz) - sg
    for k in range(1, _SCAN_STEPS + 1):
        tk = ta + k * h
        sg, _, _ = _sag_grad(
            sk, cj, kj, lx + tk * ldx, ly + tk * ldy, ev, od, ij, xa, rnj, cn, j
        )
        fk = (lz + tk * ldz) - sg
        if np.isfinite(fa) and np.isfinite(fk) and (fa < 0.0) != (fk < 0.0):
            lo = ta + (k - 1) * h
            hi = tk
            flo = fa
            for _ in range(_BISECT_STEPS):
                mid = 0.5 * (lo + hi)
                sg, _, _ = _sag_grad(
                    sk,
                    cj,
                    kj,
                    lx + mid * ldx,
                    ly + mid * ldy,
                    ev,
                    od,
                    ij,
                    xa,
                    rnj,
                    cn,
                    j,
                )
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


_bracket_root = _bracket_root_impl


def _trace_range_impl(start, stop, p0, d0, lens, lam, n_start, img_o, img_R, clip, out):
    """Trace rays start .. stop - 1 through a packed lens (see _pack) into
    the arrays ``out``."""
    (
        kind, c, k, origin, rot, ident, semi, ap, n1, n2,
        skind, cnt, even, odd, xyij, xya, rn, phase, pord, hasph, ideal,
    ) = lens  # fmt: skip
    pts, dout, opl_out, valid, img, sopl = out
    M = kind.shape[0]
    for i in range(start, stop):
        px, py, pz = p0[i, 0], p0[i, 1], p0[i, 2]
        dx, dy, dz = d0[i, 0], d0[i, 1], d0[i, 2]
        nn = np.sqrt(dx * dx + dy * dy + dz * dz)
        dx /= nn
        dy /= nn
        dz /= nn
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
            if kind[j] >= _PLANE or (sk == _CONIC and cj == 0.0):
                t = t0
                hx, hy, hz = qx, qy, qz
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
                        even, odd, xyij, xya, rn[j], cnt, j,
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
                    even, odd, xyij, xya, rn[j], cnt, j,
                )  # fmt: skip
                if not (np.isfinite(sg) and abs(hz - sg) < 1e-9):
                    ok = False
                if (not ok or abs(step) >= 1e-15) and np.isfinite(t0):
                    # Newton did not converge: bracket the first crossing
                    tb = _bracket_root(
                        sk, cj, kj, lx, ly, lz, ldx, ldy, ldz, t0,
                        even, odd, xyij, xya, rn[j], cnt, j,
                    )  # fmt: skip
                    for _ in range(_POLISH_STEPS):  # Newton from the bracket
                        if not np.isfinite(tb):
                            break
                        sb, gbx, gby = _sag_grad(
                            sk, cj, kj, lx + tb * ldx, ly + tb * ldy,
                            even, odd, xyij, xya, rn[j], cnt, j,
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
                            even, odd, xyij, xya, rn[j], cnt, j,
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
            if not (t > -1e-12):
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
    N = p0.shape[0]
    out = _outputs(N, lens[0].shape[0])
    _trace_range(0, N, p0, d0, lens, lam, n_start, img_o, img_R, clip, out)
    return out


#: Rays per task of the parallel kernel.
_BLOCK = 128


# A function of its own, not _serial_impl compiled with parallel=True:
# Numba's on-disk cache tells functions apart by name, not by options, and
# would load whichever was compiled first for both.
def _parallel_impl(p0, d0, lens, lam, n_start, img_o, img_R, clip):
    N = p0.shape[0]
    out = _outputs(N, lens[0].shape[0])
    for b in numba.prange((N + _BLOCK - 1) // _BLOCK):
        _trace_range(
            b * _BLOCK, min(N, (b + 1) * _BLOCK),
            p0, d0, lens, lam, n_start, img_o, img_R, clip, out,
        )  # fmt: skip
    return out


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
    _sag_grad = numba.njit(cache=_CACHE, error_model="numpy")(_sag_grad_impl)
    _bracket_root = numba.njit(cache=_CACHE, error_model="numpy")(_bracket_root_impl)
    _signed_len = numba.njit(cache=_CACHE, error_model="numpy")(_signed_len)
    _ideal_opl = numba.njit(cache=_CACHE, error_model="numpy")(_ideal_opl_impl)
    _outputs = numba.njit(cache=_CACHE)(_outputs_impl)
    _trace_range = numba.njit(cache=_CACHE, error_model="numpy")(_trace_range_impl)
    _kernel_serial = numba.njit(cache=_CACHE)(_serial_impl)
    _kernel_parallel = numba.njit(parallel=True, cache=_CACHE)(_parallel_impl)


def trace(seq, p0, d0, clip: bool):
    """(points, directions, opl, valid, image, n_image, surface_opl)."""
    p0 = np.ascontiguousarray(p0, dtype=float)
    d0 = np.ascontiguousarray(d0, dtype=float)
    kernel = _kernel_parallel if len(p0) >= PARALLEL_MIN_RAYS else _kernel_serial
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
    seq = rt.build_sequence(to_system(lens))
    if not supports(seq):
        return
    for n in (4, PARALLEL_MIN_RAYS):
        p0 = np.zeros((n, 3))
        p0[:, 1] = np.linspace(0.0, 0.004, n)
        p0[:, 2] = -0.01
        d0 = np.zeros((n, 3))
        d0[:, 2] = 1.0
        trace(seq, p0, d0, True)
