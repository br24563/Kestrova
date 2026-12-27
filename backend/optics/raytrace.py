"""
Sequential ray-tracing core.

Every geometric and wavefront analysis in the engine is built on this
module. It converts an :class:`OpticalSystem` (components placed along the
axis) into an ordered list of surfaces and provides:

- **Paraxial (y-nu) ray tracing** and the first-order properties derived
  from it: effective focal length, back/front focal distance, principal
  planes, aperture stop, entrance/exit pupils, paraxial image, F-numbers,
  numerical apertures and the Lagrange invariant.
- **Exact 3D real-ray tracing** (vector Snell's law and the law of
  reflection) through spheres, conics, even/odd aspheres, Forbes
  Q-polynomial aspheres, Zernike sag surfaces, toroids, diffractive
  (phase) surfaces, ideal thin lenses and mirrors, any of the surfaces with a
  figure error (:class:`FiguredShape`), with optical path length
  accumulated as sum(n * distance), aperture vignetting and total internal
  reflection detected per ray.
- **Ray aiming**: rays are aimed so that normalized pupil coordinates
  (px, py) land on the real aperture stop at (px, py) times its radius.
- **Seidel sums** (S_I..S_V, C_L, C_T) surface by surface (Welford,
  *Aberrations of Optical Systems*, ch. 8), including the aspheric
  contributions.

Modelling conventions
---------------------
- Units are meters; wavelengths in meters; indices relative to air.
- Light enters travelling in +z. Without mirrors, components are taken in
  order of position. With mirrors, the list order is the sequence and the
  direction of travel reverses at every mirror.
- A ``ThinLens`` is an *ideal paraxial lens*: it maps ray direction tangents
  as t' = t - (x, y)/f, which images every pair of conjugate planes without
  aberration. Its focal length holds at the system's reference wavelength
  (``analysis_settings.wavelength``) and scales with wavelength as
  (n_ref - 1)/(n(lambda) - 1) of its glass. Its optical-path term
  makes every ray from the lens's paraxial object point to the conjugate
  image point equal in length to the ray through the vertex, so the lens
  itself adds no wavefront aberration at any conjugate.
- ``SphericalSurface`` and the aspheric components are single refracting
  surfaces; the medium after them is their ``material`` and persists until
  the next surface changes it. ``ThickLens`` is two refracting surfaces
  with the lens glass between them.
- A ``CoordinateBreak`` decenters and tilts the coordinate frame of every
  surface after it, pivoting about its own axial position. A component's
  ``placement`` tilts and decenters that component alone; after it the axis
  goes on undisturbed or, at a mirror that bends it, along its reflection
  (:mod:`optics.placement`).
- The object is treated as at infinity when it is more than
  ``INFINITE_OBJECT_DISTANCE`` from the first surface; the field angle is
  then atan(height / distance), unless the object states one of 90 degrees
  or more (``Object.field_angle``), which no height reaches: see
  :mod:`optics.field_angles`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Optional, TypeGuard

import numpy as np
from scipy.special import eval_jacobi, jacobi

from .materials import refractive_index, F_LINE, C_LINE, D_LINE
from .placement import axis_frame, rotation as _rotation, surface_frame
from .field_angles import field_direction, relative_angle
from .models import (
    WIDE_FIELD,
    OpticalSystem,
    ThinLens,
    ThickLens,
    SphericalSurface,
    ApertureStop,
    Mirror,
)
from .advanced_surfaces import (
    AsphericSurface,
    OddAsphericSurface,
    QAsphericSurface,
    ZernikeSurface,
    DiffractiveOpticalElement,
    ToricSurface,
    XYPolynomialSurface,
    CoordinateBreak,
)

INFINITE_OBJECT_DISTANCE = 1.0e4  # meters
_FLAT_RADIUS = 1.0e9  # |R| at or above this is flat


def curvature_from_radius(radius: Optional[float]) -> float:
    if (
        radius is None
        or radius == 0
        or not math.isfinite(radius)
        or abs(radius) >= _FLAT_RADIUS
    ):
        return 0.0
    return 1.0 / radius


# =============================================================================
# Surface shapes (all in the surface's local frame, vertex at origin)
# =============================================================================


class Shape:
    """Base shape: a plane."""

    rotationally_symmetric = True

    def sag(self, x, y):
        return np.zeros(np.broadcast(x, y).shape)

    def grad(self, x, y):
        z = np.zeros(np.broadcast(x, y).shape)
        return z, z

    # Paraxial description: vertex curvature and the r^4 sag coefficient in
    # excess of the vertex sphere's own r^4 term (c^3/8).
    def vertex_curvature(self) -> float:
        return 0.0

    def quartic_excess(self) -> float:
        return 0.0

    def conic_base(self):
        """(c, k) of a conicoid the intersection can start from."""
        return self.vertex_curvature(), 0.0


class Conicoid(Shape):
    """Conic plus even (r^4, r^6, ...) and odd (r, r^3, ...) polynomial terms."""

    def __init__(self, c=0.0, k=0.0, even=(), odd=()):
        self.c, self.k = float(c), float(k)
        self.even = tuple(float(a) for a in even)
        self.odd = tuple(float(b) for b in odd)

    def _radial(self, r):
        c, k = self.c, self.k
        r2 = r * r
        arg = 1.0 - (1.0 + k) * c * c * r2
        root = np.sqrt(np.where(arg >= 0, arg, np.nan))
        s = c * r2 / (1.0 + root)
        ds = c * r / root
        for i, a in enumerate(self.even):
            p = 2 * i + 4
            s = s + a * r**p
            ds = ds + p * a * r ** (p - 1)
        for i, b in enumerate(self.odd):
            p = 2 * i + 1
            s = s + b * r**p
            ds = ds + p * b * r ** (p - 1)
        return s, ds

    def sag(self, x, y):
        return self._radial(np.hypot(x, y))[0]

    def grad(self, x, y):
        r = np.hypot(x, y)
        _, ds = self._radial(r)
        with np.errstate(invalid="ignore", divide="ignore"):
            fx = np.where(r > 0, ds * x / np.where(r > 0, r, 1.0), 0.0)
            fy = np.where(r > 0, ds * y / np.where(r > 0, r, 1.0), 0.0)
        return fx, fy

    def vertex_curvature(self):
        if self.odd and self.odd[0] != 0.0:
            raise ValueError("An r^1 odd-asphere term has no paraxial curvature")
        return self.c

    def quartic_excess(self):
        a4 = self.even[0] if self.even else 0.0
        return a4 + self.k * self.c**3 / 8.0

    def conic_base(self):
        return self.c, self.k


class RadialNumeric(Shape):
    """A rotationally symmetric sag given by a function of r."""

    def __init__(self, func, c_base=0.0, k_base=0.0, scale=1e-3):
        self.func = func
        self._c, self._k = c_base, k_base
        self.scale = scale

    def sag(self, x, y):
        return self.func(np.hypot(x, y))

    def grad(self, x, y):
        r = np.hypot(x, y)
        h = 1e-7 * self.scale
        # sag is even in r, so s(r - h) = s(|r - h|) gives a central difference
        ds = (self.func(r + h) - self.func(np.abs(r - h))) / (2 * h)
        with np.errstate(invalid="ignore", divide="ignore"):
            fx = np.where(r > 0, ds * x / np.where(r > 0, r, 1.0), 0.0)
            fy = np.where(r > 0, ds * y / np.where(r > 0, r, 1.0), 0.0)
        return fx, fy

    def _taylor(self):
        # Fit s(r) = a2 r^2 + a4 r^4 + a6 r^6 at small r.
        r = self.scale * np.array([0.02, 0.04, 0.06, 0.08])
        s = np.asarray(self.func(r), dtype=float)
        A = np.stack([r**2, r**4, r**6, r**8], axis=1)
        coef = np.linalg.solve(A, s)
        return coef[0], coef[1]

    def vertex_curvature(self):
        return 2.0 * self._taylor()[0]

    def quartic_excess(self):
        a2, a4 = self._taylor()
        c = 2.0 * a2
        return a4 - c**3 / 8.0

    def conic_base(self):
        return self._c, self._k


def _qbfs_basis(m_max: int) -> list:
    """
    Forbes Qbfs polynomials Q_0..Q_m_max as power-series coefficients in
    x = u^2. Built by Gram-Schmidt from their definition (G. W. Forbes, Opt.
    Express 15, 5218 (2007)): the departures u^2(1-u^2)Q_m(u^2) have
    orthonormal slopes under the weight 1/sqrt(1-u^2), normalised so Q_0 = 1.
    """
    # u = sin t gives du/sqrt(1-u^2) = dt, leaving a smooth integrand in t
    # that Gauss-Legendre quadrature integrates to round-off.
    x_gl, w_gl = np.polynomial.legendre.leggauss(64 + 4 * m_max)
    t = (x_gl + 1.0) * (np.pi / 4)
    u = np.sin(t)
    w = w_gl * (np.pi / 4)

    def slope(coeffs):
        x = u * u
        q = np.polynomial.polynomial.polyval(x, coeffs)
        dq = (
            np.polynomial.polynomial.polyval(
                x, np.polynomial.polynomial.polyder(coeffs)
            )
            if len(coeffs) > 1
            else 0.0
        )
        return (2 * u - 4 * u**3) * q + (u**2 - u**4) * dq * 2 * u

    def ip(a, b):
        return float(np.sum(slope(a) * slope(b) * w))

    norm0 = ip([1.0], [1.0])
    basis: list = []
    for m in range(m_max + 1):
        v = np.zeros(m + 1)
        v[m] = 1.0
        for q in basis:
            proj = ip(v, q) / norm0
            vv = np.zeros(max(len(v), len(q)))
            vv[: len(v)] += v
            vv[: len(q)] -= proj * q
            v = vv
        v = v / math.sqrt(ip(v, v) / norm0)
        if v[0] < 0:
            v = -v
        basis.append(v)
    return basis


@lru_cache(maxsize=4)
def qbfs_basis(m_max: int) -> tuple:
    return tuple(tuple(b) for b in _qbfs_basis(m_max))


def q_aspheric_sag_function(c, k, coeffs, norm_radius, q_type):
    """Radial sag function of a Forbes Qbfs or Qcon asphere."""
    coeffs = [float(a) for a in coeffs]
    rn = float(norm_radius)
    qt = (q_type or "Qbfs").lower()
    if qt not in ("qbfs", "qcon"):
        raise ValueError(f"Unknown Q-polynomial type '{q_type}' (use 'Qbfs' or 'Qcon')")
    basis = (
        [np.array(b) for b in qbfs_basis(max(len(coeffs) - 1, 0))]
        if qt == "qbfs"
        else None
    )

    def f(r):
        r = np.asarray(r, dtype=float)
        r2 = r * r
        arg = 1.0 - (1.0 + k) * c * c * r2
        root = np.sqrt(np.where(arg >= 0, arg, np.nan))
        s = c * r2 / (1.0 + root)
        if not coeffs:
            return s
        u2 = r2 / (rn * rn)
        if qt == "qbfs":
            # Qbfs is defined on a sphere (k = 0): departure normal to it.
            arg0 = 1.0 - c * c * r2
            dep = sum(
                a * np.polynomial.polynomial.polyval(u2, b)
                for a, b in zip(coeffs, basis)
            )
            return s + u2 * (1.0 - u2) / np.sqrt(arg0) * dep
        dep = sum(
            a * eval_jacobi(m, 0, 4, 2.0 * u2 - 1.0) for m, a in enumerate(coeffs)
        )
        return s + u2 * u2 * dep

    return f


def q_polynomial(coeffs, q_type) -> tuple:
    """
    The Q departure's polynomial D(x) = sum a_m Q_m(x), x = (r / R)^2, as
    power-series coefficients (lowest first): Q_m are the Qbfs polynomials,
    or for Qcon the Jacobi polynomials P_m^(0,4)(2x - 1).
    """
    coeffs = [float(a) for a in coeffs]
    if not coeffs:
        return ()
    out = np.zeros(len(coeffs))
    if q_type == "qbfs":
        for a, b in zip(coeffs, qbfs_basis(len(coeffs) - 1)):
            out[: len(b)] += a * np.array(b)
    else:
        shift = np.polynomial.Polynomial([-1.0, 2.0])
        for m, a in enumerate(coeffs):
            pm = np.polynomial.Polynomial(jacobi(m, 0, 4).coef[::-1])(shift)
            out[: m + 1] += a * pm.coef
    return tuple(float(v) for v in out)


class QAsphere(RadialNumeric):
    """
    Forbes Q asphere with an analytic slope. With x = (r / R)^2 and D(x)
    from :func:`q_polynomial`, the sag is the conic's plus

    - Qbfs: x (1 - x) D(x) / sqrt(1 - c^2 r^2);
    - Qcon: x^2 D(x).
    """

    def __init__(self, c, k, coeffs, norm_radius, q_type):
        qt = (q_type or "Qbfs").lower()
        if qt not in ("qbfs", "qcon"):
            raise ValueError(
                f"Unknown Q-polynomial type '{q_type}' (use 'Qbfs' or 'Qcon')"
            )
        self.c, self.k = float(c), float(k)
        self.rn = float(norm_radius)
        self.qbfs = qt == "qbfs"
        self.poly = q_polynomial(coeffs, qt)
        super().__init__(
            lambda r: self._radial(np.asarray(r, dtype=float))[0],
            self.c,
            self.k,
            scale=self.rn,
        )

    def _radial(self, r):
        c, k, rn = self.c, self.k, self.rn
        r2 = r * r
        arg = 1.0 - (1.0 + k) * c * c * r2
        root = np.sqrt(np.where(arg >= 0, arg, np.nan))
        s = c * r2 / (1.0 + root)
        ds = c * r / root
        if not self.poly:
            return s, ds
        x = r2 / (rn * rn)
        D = np.zeros_like(x)
        Dp = np.zeros_like(x)
        for a in reversed(self.poly):  # Horner, with the derivative
            Dp = Dp * x + D
            D = D * x + a
        if self.qbfs:
            arg0 = 1.0 - c * c * r2
            phi = np.sqrt(np.where(arg0 >= 0, arg0, np.nan))
            w = x * (1.0 - x)
            s = s + w / phi * D
            ds = (
                ds
                + (2.0 * r / (rn * rn)) * ((1.0 - 2.0 * x) * D + w * Dp) / phi
                + w * D * c * c * r / (phi * phi * phi)
            )
        else:
            s = s + x * x * D
            ds = ds + (2.0 * r / (rn * rn)) * (2.0 * x * D + x * x * Dp)
        return s, ds

    def grad(self, x, y):
        r = np.hypot(x, y)
        _, ds = self._radial(r)
        with np.errstate(invalid="ignore", divide="ignore"):
            fx = np.where(r > 0, ds * x / np.where(r > 0, r, 1.0), 0.0)
            fy = np.where(r > 0, ds * y / np.where(r > 0, r, 1.0), 0.0)
        return fx, fy


def _conic_sag_grad(c: float, k: float, x, y):
    """Sag of a conic and its x and y derivatives."""
    r2 = x * x + y * y
    arg = 1.0 - (1.0 + k) * c * c * r2
    root = np.sqrt(np.where(arg >= 0, arg, np.nan))
    s = c * r2 / (1.0 + root)
    g = c / root  # d sag / dr = c r / root, so d sag / dx = c x / root
    return s, g * x, g * y


def zernike_xy_terms(coeffs) -> tuple:
    """
    The sum of Noll-normalised Zernike terms c_j Z_j as monomials
    ((i, j, C_ij), ...) in u = rho cos(theta), v = rho sin(theta). The
    expansion is exact: rho^|m| cos(m theta) and rho^|m| sin(|m| theta) are
    the real and imaginary parts of (u + i v)^|m|, and the rest of each
    radial term is a power of u^2 + v^2.
    """
    from .zernike.zernike import _noll_to_nm

    total: dict = {}
    for index, a in enumerate(coeffs, start=1):
        a = float(a)
        if not a:
            continue
        n, m = _noll_to_nm(index)
        am = abs(m)
        norm = math.sqrt(n + 1.0) if m == 0 else math.sqrt(2.0 * (n + 1.0))
        # (u + i v)^|m|: the cosine terms have even powers of v, the sine odd
        angular = []
        term: dict = {}
        for t in range(1 if m < 0 else 0, am + 1, 2):
            angular.append((am - t, t, math.comb(am, t) * (-1) ** (t // 2)))
        for kk in range((n - am) // 2 + 1):
            radial = ((-1) ** kk * math.factorial(n - kk)) // (
                math.factorial(kk)
                * math.factorial((n + am) // 2 - kk)
                * math.factorial((n - am) // 2 - kk)
            )
            q = (n - am) // 2 - kk  # this term is rho^|m| (u^2 + v^2)^q
            for sv in range(q + 1):
                for i, j, w in angular:
                    key = (i + 2 * (q - sv), j + 2 * sv)
                    term[key] = term.get(key, 0) + radial * math.comb(q, sv) * w
        # the weights so far are exact integers; scale them once
        for key, w in term.items():
            total[key] = total.get(key, 0.0) + norm * a * w
    return tuple((i, j, v) for (i, j), v in sorted(total.items()) if v != 0.0)


class XYPolynomialShape(Shape):
    """Sag = base conic + sum C_ij (x/R)^i (y/R)^j over a normalisation
    radius R (Code V XYP, Zemax extended polynomial)."""

    rotationally_symmetric = False

    def __init__(self, c=0.0, k=0.0, terms=(), norm_radius=1.0):
        self.c, self.k = float(c), float(k)
        self.rn = float(norm_radius)
        self.terms = tuple((int(i), int(j), float(a)) for i, j, a in terms if a)

    def sag(self, x, y):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        s = _conic_sag_grad(self.c, self.k, x, y)[0]
        u, v = x / self.rn, y / self.rn
        for i, j, a in self.terms:
            s = s + a * u**i * v**j
        return s

    def grad(self, x, y):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        _, fx, fy = _conic_sag_grad(self.c, self.k, x, y)
        u, v = x / self.rn, y / self.rn
        for i, j, a in self.terms:
            if i:
                fx = fx + a * i * u ** (i - 1) * v**j / self.rn
            if j:
                fy = fy + a * j * u**i * v ** (j - 1) / self.rn
        return fx, fy

    def vertex_curvature(self):
        # meridional (y-z) curvature: the base's plus 2 C_02 / R^2
        c02 = sum(a for i, j, a in self.terms if (i, j) == (0, 2))
        return self.c + 2.0 * c02 / self.rn**2

    def conic_base(self):
        return self.c, self.k


class ZernikeShape(XYPolynomialShape):
    """Sag = base conic + sum c_j Z_j(rho, theta) (Noll-normalised),
    rho = r / norm_radius. Held as the equivalent XY polynomial
    (:func:`zernike_xy_terms`), so the gradient is analytic."""

    def __init__(self, coeffs, norm_radius, c=0.0, k=0.0):
        self.coeffs = [float(a) for a in coeffs]
        super().__init__(c, k, zernike_xy_terms(self.coeffs), norm_radius)


class YToroid(Shape):
    """
    Y-toroid (Code V 'YTO'): a conic in the y-z plane with vertex curvature
    cy, swept about an axis parallel to y at distance 1/cx from the vertex.
    cx = 0 gives a cylinder.
    """

    rotationally_symmetric = False

    def __init__(self, cy, cx, k=0.0):
        self.cy, self.cx, self.k = float(cy), float(cx), float(k)

    def _zy(self, y):
        arg = 1.0 - (1.0 + self.k) * self.cy**2 * y * y
        return self.cy * y * y / (1.0 + np.sqrt(np.where(arg >= 0, arg, np.nan)))

    def sag(self, x, y):
        zy = self._zy(np.asarray(y, dtype=float))
        if self.cx == 0.0:
            return zy + 0.0 * np.asarray(x)
        R = 1.0 / self.cx
        arg = (R - zy) ** 2 - np.asarray(x) ** 2
        return R - np.sign(R) * np.sqrt(np.where(arg >= 0, arg, np.nan))

    def grad(self, x, y):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        arg = 1.0 - (1.0 + self.k) * self.cy**2 * y * y
        root = np.sqrt(np.where(arg >= 0, arg, np.nan))
        zy = self.cy * y * y / (1.0 + root)
        zyp = self.cy * y / root
        if self.cx == 0.0:
            return 0.0 * x + 0.0 * zyp, zyp + 0.0 * x
        R = 1.0 / self.cx
        g = (R - zy) ** 2 - x**2
        sq = np.sqrt(np.where(g >= 0, g, np.nan))
        sgn = np.sign(R)
        return sgn * x / sq, sgn * (R - zy) * zyp / sq

    def vertex_curvature(self):
        return self.cy  # meridional curvature

    def conic_base(self):
        return 0.0, 0.0


class FiguredShape(Shape):
    """
    Any shape with a small error of its figure added to the sag:

        a (x^2 - y^2) + 2 b x y + s2 r^2 + s4 r^4

    with ``figure`` = (a, b, s2, s4). The first two terms are an astigmatic
    error along any direction, the others one that is symmetric about the axis
    (:mod:`optics.tolerancing` makes both, from fringes).

    Rays meet and leave the whole shape exactly. The first-order properties
    are those of the shape without the error, because an irregularity is what
    is left of a surface's error once its power is taken out: the mean
    curvature of the astigmatic part is none, and the s2 term balances the s4
    term over the aperture. The latter counts in the Seidel sums.
    """

    def __init__(self, base: Shape, figure):
        self.base = base
        self.figure = tuple(float(v) for v in figure)
        self.rotationally_symmetric = base.rotationally_symmetric and not any(
            self.figure[:2]
        )

    @staticmethod
    def added(figure, x, y):
        """The sag that ``figure`` adds."""
        a, b, s2, s4 = figure
        r2 = x * x + y * y
        return a * (x * x - y * y) + 2.0 * b * x * y + r2 * (s2 + s4 * r2)

    def sag(self, x, y):
        return self.base.sag(x, y) + self.added(self.figure, x, y)

    def grad(self, x, y):
        a, b, s2, s4 = self.figure
        fx, fy = self.base.grad(x, y)
        ds = 2.0 * s2 + 4.0 * s4 * (x * x + y * y)
        return (
            fx + 2.0 * (a * x + b * y) + ds * x,
            fy + 2.0 * (b * x - a * y) + ds * y,
        )

    def vertex_curvature(self) -> float:
        return self.base.vertex_curvature()

    def quartic_excess(self) -> float:
        return self.base.quartic_excess() + self.figure[3]

    def conic_base(self):
        return self.base.conic_base()


# =============================================================================
# Surfaces and sequences
# =============================================================================


@dataclass
class Surface:
    """One surface of the sequence."""

    kind: str  # refract | reflect | ideal | stop | dummy
    z: float  # vertex position along the local axis
    shape: Shape = field(default_factory=Shape)
    n_before: float = 1.0  # unsigned indices at the trace wavelength
    n_after: float = 1.0
    dn_before: float = 0.0  # n_F - n_C of the media (for colour sums)
    dn_after: float = 0.0
    semi_aperture: Optional[float] = None
    focal_length: Optional[float] = None  # ideal lens
    ideal_dispersion: float = 0.0  # 1/V of an ideal lens's glass
    phase: Optional[tuple] = None  # DOE: (coeffs, order)
    obscuration: Optional[float] = None  # radius of a central obscuration
    # ("rectangular" | "elliptical", half-width in x, half-width in y)
    aperture_xy: Optional[tuple] = None
    coating: Optional[dict] = None  # CoatingSpec data (polarization tracing)
    component_id: str = ""
    label: str = ""
    material_after: Optional[str] = None
    direction: int = 1  # +1 or -1: travel along local z after
    origin: np.ndarray = field(default_factory=lambda: np.zeros(3))
    rotation: np.ndarray = field(default_factory=lambda: np.eye(3))
    #: Rotation of the axis along which the space after the surface is
    #: measured, where that is not the surface's own (None: it is).
    axis_after: Optional[np.ndarray] = None

    @property
    def curvature(self) -> float:
        return self.shape.vertex_curvature()


@dataclass
class Sequence:
    surfaces: list
    wavelength: float
    object_z: float
    object_height: float
    object_infinite: bool
    image_z: float
    image_origin: np.ndarray
    image_rotation: np.ndarray
    image_direction: int
    n_object: float
    n_image: float
    stop_index: int
    #: The full field angle when it is 90 degrees or more (Object.field_angle).
    object_angle: Optional[float] = None
    # caches filled on first use (not part of the sequence's definition)
    _stop_sub: Any = field(default=None, repr=False, compare=False)
    _axis_side: Any = field(default=None, repr=False, compare=False)
    _fast_pack: Any = field(default=None, repr=False, compare=False)


def _medium_index(material: Optional[str], wavelength: float) -> float:
    if not material or material.lower() == "air":
        return 1.0
    return refractive_index(material, wavelength)


def _medium_dn(material: Optional[str]) -> float:
    if not material or material.lower() == "air":
        return 0.0
    try:
        return refractive_index(material, F_LINE) - refractive_index(material, C_LINE)
    except ValueError:
        return 0.0


def ordered_components(system: OpticalSystem) -> list:
    comps = list(system.components)
    if any(isinstance(c, Mirror) for c in comps):
        return comps
    return sorted(comps, key=lambda c: c.position)


def ideal_lens_focal_length(
    lens: ThinLens, wavelength: float, reference_wavelength: float
) -> float:
    """
    Focal length of a ThinLens at a wavelength. The specified focal length
    holds at the reference wavelength and scales with the glass dispersion
    as (n_ref - 1) / (n(lambda) - 1).
    """
    f = lens.focal_length
    if not math.isfinite(f) or wavelength == reference_wavelength:
        return f
    nr = refractive_index(lens.material, reference_wavelength)
    nl = refractive_index(lens.material, wavelength)
    return f * (nr - 1.0) / (nl - 1.0)


def _shape_for(comp) -> Shape:
    if isinstance(comp, (SphericalSurface,)):
        return Conicoid(curvature_from_radius(comp.radius))
    if isinstance(comp, OddAsphericSurface):
        return Conicoid(
            curvature_from_radius(comp.radius),
            comp.conic,
            comp.aspheric_coeffs,
            comp.odd_coeffs,
        )
    if isinstance(comp, AsphericSurface):
        return Conicoid(
            curvature_from_radius(comp.radius), comp.conic, comp.aspheric_coeffs
        )
    if isinstance(comp, QAsphericSurface):
        c = curvature_from_radius(comp.radius)
        k = comp.conic if (comp.q_type or "").lower() == "qcon" else 0.0
        return QAsphere(c, k, comp.coefficients, comp.norm_radius, comp.q_type)
    if isinstance(comp, ZernikeSurface):
        return ZernikeShape(
            comp.zernike_coeffs,
            comp.norm_radius,
            curvature_from_radius(comp.radius),
            comp.conic,
        )
    if isinstance(comp, XYPolynomialSurface):
        return XYPolynomialShape(
            curvature_from_radius(comp.radius),
            comp.conic,
            comp.terms,
            comp.norm_radius,
        )
    if isinstance(comp, DiffractiveOpticalElement):
        return Conicoid(curvature_from_radius(comp.radius), comp.conic)
    if isinstance(comp, ToricSurface):
        return YToroid(
            curvature_from_radius(comp.radius_tangential),
            curvature_from_radius(comp.radius_sagittal),
            comp.conic,
        )
    if isinstance(comp, Mirror):
        if comp.surface_shape:
            return _shape_for(mirror_shape_component(comp))
        return Conicoid(curvature_from_radius(comp.radius), comp.conic)
    return Shape()


#: Surface components whose shape a mirror can take.
_MIRROR_SHAPES = {
    "aspheric": AsphericSurface,
    "odd_aspheric": OddAsphericSurface,
    "q_aspheric": QAsphericSurface,
    "toric": ToricSurface,
    "zernike": ZernikeSurface,
    "xy_polynomial": XYPolynomialSurface,
}


def mirror_shape_component(mirror):
    """The surface component a shaped mirror takes its sag from."""
    data = dict(mirror.surface_shape)
    kind = data.get("type")
    if kind not in _MIRROR_SHAPES:
        raise ValueError(
            f"{mirror.id}: a mirror cannot have the shape of a '{kind}' surface"
        )
    data.update(id=mirror.id, position=mirror.position)
    return _MIRROR_SHAPES[kind].model_validate(data)


def _apply_aperture_shape(comp, surface: "Surface") -> None:
    """Copy a component's obscuration, non-circular aperture, coating and
    figure error to one of its surfaces."""
    if comp._figure and surface.kind in ("refract", "reflect"):
        surface.shape = FiguredShape(surface.shape, comp._figure)
    if getattr(comp, "coating", None):
        surface.coating = comp.coating
    if comp.obscuration_diameter:
        surface.obscuration = comp.obscuration_diameter / 2.0
    if comp.aperture_shape != "circular":
        hx, hy = comp.aperture_half_x, comp.aperture_half_y
        if not (hx and hy and hx > 0 and hy > 0):
            raise ValueError(
                f"{comp.id}: a {comp.aperture_shape} aperture needs positive "
                "half-widths in x and y"
            )
        surface.aperture_xy = (comp.aperture_shape, float(hx), float(hy))


def build_sequence(
    system: OpticalSystem,
    wavelength: Optional[float] = None,
    index_offsets: Optional[dict] = None,
) -> Sequence:
    """
    Convert a system into its surface sequence at one wavelength.

    ``index_offsets`` maps a material name to an index change added to it
    (used for temperature and melt-tolerance analyses).
    """
    if wavelength is None:
        wavelength = system.analysis_settings.wavelength
    offsets = index_offsets or {}

    env = system.environment
    at_reference = env is None or (env.temperature == 20.0 and env.pressure == 101325.0)

    def med_index(material):
        if at_reference or not material or str(material).lower() == "air":
            n = _medium_index(material, wavelength)
        else:
            from .environment import glass_index

            n = glass_index(material, wavelength, env.temperature, env.pressure)
        if material and material in offsets:
            n += offsets[material]
        return n

    surfaces: list[Surface] = []
    medium: Optional[str] = None
    direction = 1
    O = np.zeros(3)  # global position of the frame's pivot
    R = np.eye(3)  # frame rotation
    pivot = 0.0  # axial coordinate of the pivot
    shift = 0.0  # by which a component is moved along the axis by itself

    def frame(z):
        # global position of the point at axial coordinate z on the current axis
        return O + R @ np.array([0.0, 0.0, z - pivot])

    def add(kind, z, shape=None, new_medium=None, keep_medium=True, **kw):
        nonlocal medium
        n_b = med_index(medium)
        dn_b = _medium_dn(medium)
        after = medium if keep_medium else new_medium
        z = z + shift
        s = Surface(
            kind=kind,
            z=z,
            shape=shape or Shape(),
            n_before=n_b,
            n_after=med_index(after),
            dn_before=dn_b,
            dn_after=_medium_dn(after),
            material_after=after,
            direction=direction,
            origin=frame(z),
            rotation=R.copy(),
            **kw,
        )
        surfaces.append(s)
        medium = after
        return s

    for comp in ordered_components(system):
        cid = comp.id
        if isinstance(comp, CoordinateBreak):
            # New frame: decenter and tilt about this axial position.
            p_old = frame(comp.position)
            dec = np.array([comp.decenter_x, comp.decenter_y, comp.decenter_z])
            R_new = R @ _rotation(comp.tilt_x, comp.tilt_y, comp.tilt_z)
            if comp.order == "decenter_then_tilt":
                O = p_old + R @ dec
            else:
                O = p_old + R_new @ dec
            R = R_new
            pivot = comp.position
            continue
        placed, first_of_it = comp.placement, len(surfaces)
        if placed is not None:
            if placed.bend and not isinstance(comp, Mirror):
                raise ValueError(f"{cid}: only a mirror can bend the axis")
            axis = O, R, pivot
            at = comp.position - placed.pivot
            here = frame(at)
            moved, turn = surface_frame(placed)
            O, R = here + R @ moved, R @ turn
            shift = placed.decenter_z
            pivot = at + shift
        if isinstance(comp, ThinLens):
            f = ideal_lens_focal_length(
                comp, wavelength, system.analysis_settings.wavelength
            )
            try:
                nd = refractive_index(comp.material, D_LINE)
                V = (nd - 1.0) / (
                    refractive_index(comp.material, F_LINE)
                    - refractive_index(comp.material, C_LINE)
                )
                inv_v = 1.0 / V
            except ValueError:
                inv_v = 0.0
            add(
                "ideal",
                comp.position,
                focal_length=f,
                ideal_dispersion=inv_v,
                semi_aperture=comp.aperture_diameter / 2.0,
                component_id=cid,
                label=f"{cid}",
            )
        elif isinstance(comp, ThickLens):
            outer = medium
            semi = comp.aperture_diameter / 2.0
            z1 = comp.position
            z2 = comp.position + direction * comp.thickness
            add(
                "refract",
                z1,
                Conicoid(curvature_from_radius(comp.radius1)),
                new_medium=comp.material,
                keep_medium=False,
                semi_aperture=semi,
                component_id=cid,
                label=f"{cid}.front",
            )
            add(
                "refract",
                z2,
                Conicoid(curvature_from_radius(comp.radius2)),
                new_medium=outer,
                keep_medium=False,
                semi_aperture=semi,
                component_id=cid,
                label=f"{cid}.back",
            )
        elif isinstance(comp, SphericalSurface):
            surf_semi = comp.aperture_diameter / 2.0 if comp.aperture_diameter else None
            add(
                "refract",
                comp.position,
                _shape_for(comp),
                new_medium=comp.material,
                keep_medium=False,
                semi_aperture=surf_semi,
                component_id=cid,
                label=cid,
            )
        elif isinstance(comp, DiffractiveOpticalElement):
            add(
                "refract",
                comp.position,
                _shape_for(comp),
                new_medium=comp.material,
                keep_medium=False,
                semi_aperture=comp.aperture_diameter / 2.0,
                phase=(tuple(comp.phase_coeffs), comp.diffraction_order),
                component_id=cid,
                label=cid,
            )
        elif isinstance(
            comp,
            (
                AsphericSurface,
                OddAsphericSurface,
                QAsphericSurface,
                ZernikeSurface,
                ToricSurface,
                XYPolynomialSurface,
            ),
        ):
            add(
                "refract",
                comp.position,
                _shape_for(comp),
                new_medium=comp.material,
                keep_medium=False,
                semi_aperture=comp.aperture_diameter / 2.0,
                component_id=cid,
                label=cid,
            )
        elif isinstance(comp, ApertureStop):
            add(
                "stop",
                comp.position,
                semi_aperture=comp.diameter / 2.0,
                component_id=cid,
                label=cid,
            )
        elif isinstance(comp, Mirror):
            semi = (comp.aperture_diameter or comp.width) / 2.0
            s = add(
                "reflect",
                comp.position,
                _shape_for(comp),
                semi_aperture=semi,
                component_id=cid,
                label=f"{cid}.mirror",
            )
            direction = -direction
            s.direction = direction
        else:
            raise ValueError(f"Unsupported component type: {type(comp).__name__}")
        if placed is not None:
            if placed.bend:
                moved, turn = axis_frame(placed)
                O, R = here + axis[1] @ moved, axis[1] @ turn
            else:
                O, R, pivot = axis
            shift = 0.0
            for s in surfaces[first_of_it:]:
                s.axis_after = R.copy()

    by_id = {c.id: c for c in system.components}
    for s_ in surfaces:
        comp_ = by_id.get(s_.component_id)
        if comp_ is not None:
            _apply_aperture_shape(comp_, s_)

    # Check that the sequence moves consistently along the axis.
    prev_z = system.object.position
    d = 1
    for s in surfaces:
        if (s.z - prev_z) * d < -1e-12:
            raise ValueError(
                f"Surface {s.label} at z={s.z:.6g} m lies behind the light "
                f"travelling {'+' if d > 0 else '-'}z from z={prev_z:.6g} m; "
                "list components in the order light meets them."
            )
        prev_z = s.z
        d = s.direction

    if not surfaces:
        raise ValueError("System has no optical surfaces")

    first_z = surfaces[0].z
    obj_dist = first_z - system.object.position
    infinite = obj_dist > INFINITE_OBJECT_DISTANCE
    stop_index = _find_stop(surfaces, system, wavelength)
    return Sequence(
        surfaces=surfaces,
        wavelength=wavelength,
        object_z=system.object.position,
        object_height=system.object.height,
        object_infinite=infinite,
        image_z=system.image_plane.position,
        image_origin=frame(system.image_plane.position),
        image_rotation=R.copy(),
        image_direction=direction,
        n_object=1.0,
        n_image=med_index(medium),
        stop_index=stop_index,
        object_angle=system.object.field_angle if infinite else None,
    )


# =============================================================================
# Paraxial trace
# =============================================================================


def _surface_power(s: Surface, nb: float, na: float) -> float:
    """Power phi with signed indices nb, na (n'u' = nu - y phi)."""
    if s.kind == "ideal":
        f = s.focal_length
        assert f is not None  # every ideal surface carries one
        return 0.0 if not math.isfinite(f) else 1.0 / f * abs(nb)
    if s.phase is not None:
        coeffs, order = s.phase
        c1 = coeffs[0] if coeffs else 0.0
        # psi = (m lambda / 2pi) Phi ; psi ~ -phi r^2 / 2  =>  phi = -2 c1 m lambda/2pi
        diffractive = -2.0 * c1 * order * s_wavelength_holder[0] / (2 * math.pi)
        return diffractive + s.curvature * (na - nb)
    if s.kind in ("stop", "dummy"):
        return 0.0
    return s.curvature * (na - nb)


# wavelength of the sequence being traced (needed by DOE power)
s_wavelength_holder = [D_LINE]


def signed_indices(seq: Sequence) -> list:
    """(n_before, n_after) with the sign of the travel direction."""
    out = []
    d = 1
    for s in seq.surfaces:
        nb = d * s.n_before
        d_after = s.direction
        na = d_after * s.n_after
        out.append((nb, na))
        d = d_after
    return out


@dataclass
class ParaxialRay:
    y: np.ndarray  # height at each surface
    nu_before: np.ndarray
    nu_after: np.ndarray
    u_before: np.ndarray
    u_after: np.ndarray
    y_object_space: float  # height at the first surface
    u_object_space: float


def paraxial_trace(seq: Sequence, y1: float, u0: float) -> ParaxialRay:
    """
    Trace a paraxial ray that arrives at the first surface at height y1 with
    slope u0 (object space, travelling +z).
    """
    s_wavelength_holder[0] = seq.wavelength
    idx = signed_indices(seq)
    n = len(seq.surfaces)
    ys = np.zeros(n)
    nub = np.zeros(n)
    nua = np.zeros(n)
    ub = np.zeros(n)
    ua = np.zeros(n)
    y = y1
    nu = idx[0][0] * u0
    for i, s in enumerate(seq.surfaces):
        nb, na = idx[i]
        if i > 0:
            t = s.z - seq.surfaces[i - 1].z
            y = y + t * nu / idx[i - 1][1]
        ys[i] = y
        nub[i] = nu
        ub[i] = nu / nb
        phi = _surface_power(s, nb, na)
        nu = nu - y * phi
        nua[i] = nu
        ua[i] = nu / na
    return ParaxialRay(ys, nub, nua, ub, ua, y1, u0)


def _ray_at_first_surface_from_object(seq: Sequence, h: float, u: float):
    """(y1, u0) for a ray from object height h with slope u (finite object)."""
    d = seq.surfaces[0].z - seq.object_z
    return h + u * d, u


def _find_stop(surfaces: list, system: OpticalSystem, wavelength: float) -> int:
    for i, s in enumerate(surfaces):
        if s.kind == "stop":
            return i
    # No explicit stop: the surface that limits an axial ray's height.
    seq = Sequence(
        surfaces,
        wavelength,
        system.object.position,
        system.object.height,
        (surfaces[0].z - system.object.position) > INFINITE_OBJECT_DISTANCE,
        system.image_plane.position,
        np.zeros(3),
        np.eye(3),
        1,
        1.0,
        1.0,
        0,
    )
    if seq.object_infinite:
        pr = paraxial_trace(seq, 1.0, 0.0)
    else:
        y1, u0 = _ray_at_first_surface_from_object(seq, 0.0, 1.0)
        pr = paraxial_trace(seq, y1, u0)
    best, best_ratio = 0, math.inf
    for i, s in enumerate(surfaces):
        if s.semi_aperture is None or abs(pr.y[i]) < 1e-300:
            continue
        ratio = s.semi_aperture / abs(pr.y[i])
        if ratio < best_ratio - 1e-12:
            best, best_ratio = i, ratio
    return best


@dataclass
class FirstOrder:
    """First-order (paraxial) properties of a system at one wavelength."""

    wavelength: float
    efl: float  # effective focal length (inf if afocal)
    power: float
    bfl: float  # last surface to rear focal point
    ffl: float  # first surface to front focal point (signed, front)
    rear_principal_z: float
    front_principal_z: float
    rear_focal_z: float
    front_focal_z: float
    stop_index: int
    stop_semi_diameter: float
    entrance_pupil_z: float
    entrance_pupil_semi_diameter: float
    exit_pupil_z: float
    exit_pupil_semi_diameter: float
    image_z: float  # paraxial image position
    image_height: float  # paraxial image height of the field edge
    magnification: float  # transverse magnification (0 at infinity)
    object_infinite: bool
    field_angle: float  # radians (object at infinity)
    f_number: float  # EFL / entrance pupil diameter
    working_f_number: float  # 1 / (2 n' |u'|) of the marginal ray
    na_image: float  # n' |u'| of the marginal ray (paraxial)
    na_object: float
    lagrange_invariant: float
    n_image: float
    marginal: ParaxialRay
    chief: ParaxialRay

    @property
    def ideal_image(self) -> str:
        """What ``image_height`` is the height of, and distortion is measured
        against: "paraxial", f tan(theta) at infinity, or "f_theta" for a
        field of 90 degrees or more, which has no such image."""
        wide = self.object_infinite and abs(self.field_angle) >= WIDE_FIELD
        return "f_theta" if wide else "paraxial"


def _solve_linear(f0, f1, target):
    """Given values f(0)=f0 and f(1)=f1 of a linear function, return x with f(x)=target."""
    if abs(f1 - f0) < 1e-300:
        raise ValueError("Degenerate paraxial ray construction")
    return (target - f0) / (f1 - f0)


_ROUNDOFF = 1e-10


def _angle_is_zero(u: float, trace, span: float, z_scale: float = 0.0) -> bool:
    """True when a paraxial angle is zero to round-off, judged against the
    largest angle and height/span in the same trace (an afocal output
    otherwise shows up as an image ~1e14 m away). Surface positions far
    from the origin carry absolute round-off ~eps * |z|, which perturbs the
    spacings by that relative amount."""
    scale = max(
        max((abs(v) for v in trace.u_after), default=0.0),
        max((abs(v) for v in trace.y), default=0.0) / span,
    )
    tol = max(_ROUNDOFF, 64.0 * np.finfo(float).eps * z_scale / span)
    return abs(u) <= tol * scale


def first_order(
    system: OpticalSystem,
    wavelength: Optional[float] = None,
    seq: Optional[Sequence] = None,
) -> FirstOrder:
    """Compute all first-order properties from paraxial ray traces."""
    if seq is None:
        seq = build_sequence(system, wavelength)
    surfaces = seq.surfaces
    st = seq.stop_index
    stop = surfaces[st]
    if stop.semi_aperture is None:
        raise ValueError("The aperture stop has no defined diameter")
    idx = signed_indices(seq)
    n_img = idx[-1][1]
    last = surfaces[-1]

    span = max(abs(last.z - surfaces[0].z), 1e-3)
    z_scale = max(abs(sf.z) for sf in surfaces)

    # Power: parallel ray of unit height.
    pr = paraxial_trace(seq, 1.0, 0.0)
    nu_out = pr.nu_after[-1]
    afocal = _angle_is_zero(pr.u_after[-1], pr, span, z_scale)
    power = 0.0 if afocal else -nu_out / 1.0
    efl = math.inf if power == 0.0 else 1.0 / power
    u_out = pr.u_after[-1]
    if not afocal:
        rear_focal_z = last.z - pr.y[-1] / u_out
        bfl = (rear_focal_z - last.z) * seq.image_direction  # along the travel
    else:
        rear_focal_z = bfl = math.inf
    rear_principal_z = rear_focal_z - (n_img * efl if math.isfinite(efl) else 0.0)

    # Front focal point: ray leaving parallel in image space, traced via
    # linearity: find the object-space ray with u_out = 0 through height 1 at
    # the first surface.
    a = paraxial_trace(seq, 1.0, 0.0)
    b = paraxial_trace(seq, 1.0, 1.0)
    if abs(b.u_after[-1] - a.u_after[-1]) > 1e-300 and math.isfinite(efl):
        s_par = _solve_linear(a.u_after[-1], b.u_after[-1], 0.0)
        u0 = s_par
        front_focal_z = surfaces[0].z - 1.0 / u0 if abs(u0) > 1e-300 else -math.inf
        ffl = surfaces[0].z - front_focal_z
        front_principal_z = front_focal_z + efl
    else:
        front_focal_z = front_principal_z = -math.inf
        ffl = math.inf

    # Marginal ray: axial object point to stop edge.
    if seq.object_infinite:
        m0 = paraxial_trace(seq, 0.0, 0.0)
        m1 = paraxial_trace(seq, 1.0, 0.0)
        k = _solve_linear(m0.y[st], m1.y[st], stop.semi_aperture)
        marginal = paraxial_trace(seq, k, 0.0)
    else:
        y1a, u0a = _ray_at_first_surface_from_object(seq, 0.0, 0.0)
        y1b, u0b = _ray_at_first_surface_from_object(seq, 0.0, 1.0)
        m0 = paraxial_trace(seq, y1a, u0a)
        m1 = paraxial_trace(seq, y1b, u0b)
        k = _solve_linear(m0.y[st], m1.y[st], stop.semi_aperture)
        y1, u0 = _ray_at_first_surface_from_object(seq, 0.0, k)
        marginal = paraxial_trace(seq, y1, u0)

    # Chief ray: field edge through stop centre.
    first_z = surfaces[0].z
    if seq.object_infinite:
        dist = first_z - seq.object_z
        u_field = seq.object_height / dist
        c0 = paraxial_trace(seq, 0.0, u_field)
        c1 = paraxial_trace(seq, 1.0, u_field)
        k = _solve_linear(c0.y[st], c1.y[st], 0.0)
        chief = paraxial_trace(seq, k, u_field)
        # From 90 degrees on the height is the distance times the angle
        # itself, so the paraxial chief ray's slope is the angle (radians) and
        # the paraxial image height f-theta: a tangent would mean nothing.
        field_angle = seq.object_angle or math.atan(u_field)
    else:
        h = seq.object_height
        y1a, u0a = _ray_at_first_surface_from_object(seq, h, 0.0)
        y1b, u0b = _ray_at_first_surface_from_object(seq, h, 1.0)
        c0 = paraxial_trace(seq, y1a, u0a)
        c1 = paraxial_trace(seq, y1b, u0b)
        k = _solve_linear(c0.y[st], c1.y[st], 0.0)
        y1, u0 = _ray_at_first_surface_from_object(seq, h, k)
        chief = paraxial_trace(seq, y1, u0)
        field_angle = 0.0

    # Pupils (paraxial images of the stop), located with a chief ray of
    # nominal field: pupil positions do not depend on the field size.
    if seq.object_infinite:
        q0 = paraxial_trace(seq, 0.0, 1e-3)
        q1 = paraxial_trace(seq, 1.0, 1e-3)
        kq = _solve_linear(q0.y[st], q1.y[st], 0.0)
        pupil_chief = paraxial_trace(seq, kq, 1e-3)
    else:
        hq = 1e-3
        y1a, u0a = _ray_at_first_surface_from_object(seq, hq, 0.0)
        y1b, u0b = _ray_at_first_surface_from_object(seq, hq, 1.0)
        q0 = paraxial_trace(seq, y1a, u0a)
        q1 = paraxial_trace(seq, y1b, u0b)
        kq = _solve_linear(q0.y[st], q1.y[st], 0.0)
        y1, u0 = _ray_at_first_surface_from_object(seq, hq, kq)
        pupil_chief = paraxial_trace(seq, y1, u0)
    if abs(pupil_chief.u_object_space) > 1e-300:
        ep_z = first_z - pupil_chief.y_object_space / pupil_chief.u_object_space
    else:
        ep_z = math.inf
    if seq.object_infinite:
        ep_semi = abs(marginal.y_object_space)
    elif math.isfinite(ep_z):
        ep_semi = abs(
            marginal.y_object_space + marginal.u_object_space * (ep_z - first_z)
        )
    else:
        ep_semi = math.inf
    uc_out = pupil_chief.u_after[-1]
    if not _angle_is_zero(uc_out, pupil_chief, span, z_scale):
        xp_z = last.z - pupil_chief.y[-1] / uc_out
        xp_semi = abs(marginal.y[-1] + marginal.u_after[-1] * (xp_z - last.z))
    else:
        xp_z, xp_semi = math.inf, math.inf

    # Paraxial image.
    um = marginal.u_after[-1]
    if not _angle_is_zero(um, marginal, span, z_scale):
        image_z = last.z - marginal.y[-1] / um
    else:
        image_z = math.inf
    if math.isfinite(image_z):
        image_height = chief.y[-1] + chief.u_after[-1] * (image_z - last.z)
    else:
        image_height = math.inf

    if seq.object_infinite:
        magnification = 0.0
        na_object = 0.0
    else:
        magnification = (
            image_height / seq.object_height
            if seq.object_height
            else (
                (marginal.nu_before[0]) / (marginal.nu_after[-1])
                if abs(marginal.nu_after[-1]) > 0
                else 0.0
            )
        )
        na_object = abs(marginal.nu_before[0])

    # Lagrange invariant H = n (u_bar y - u y_bar) at the first surface.
    H = idx[0][0] * (
        chief.u_before[0] * marginal.y[0] - marginal.u_before[0] * chief.y[0]
    )
    na_image = abs(marginal.nu_after[-1])
    epd = 2.0 * ep_semi
    f_number = abs(efl) / epd if math.isfinite(efl) and epd > 0 else math.inf
    working_f = 1.0 / (2.0 * na_image) if na_image > 0 else math.inf

    if not seq.object_infinite and not seq.object_height:
        image_height = 0.0
    return FirstOrder(
        wavelength=seq.wavelength,
        efl=efl,
        power=power,
        bfl=bfl,
        ffl=ffl,
        rear_principal_z=rear_principal_z,
        front_principal_z=front_principal_z,
        rear_focal_z=rear_focal_z,
        front_focal_z=front_focal_z,
        stop_index=st,
        stop_semi_diameter=stop.semi_aperture,
        entrance_pupil_z=ep_z,
        entrance_pupil_semi_diameter=ep_semi,
        exit_pupil_z=xp_z,
        exit_pupil_semi_diameter=xp_semi,
        image_z=image_z,
        image_height=image_height,
        magnification=magnification,
        object_infinite=seq.object_infinite,
        field_angle=field_angle,
        f_number=f_number,
        working_f_number=working_f,
        na_image=na_image,
        na_object=na_object,
        lagrange_invariant=H,
        n_image=abs(n_img),
        marginal=marginal,
        chief=chief,
    )


# =============================================================================
# Real ray tracing
# =============================================================================


@dataclass
class RayBundle:
    """Result of tracing N rays (arrays have a leading ray axis)."""

    points: np.ndarray  # (N, M+2, 3): start, each surface, image plane (global)
    directions: np.ndarray  # (N, 3) final unit direction (global)
    opl: np.ndarray  # (N,) optical path from the start to the image plane
    valid: np.ndarray  # (N,) bool
    image: np.ndarray  # (N, 3) image-plane intersection (global)
    n_image: float
    surface_opl: np.ndarray  # (N, M+1) cumulative OPL at each surface and image


_EYE3 = np.eye(3)


def _is_identity(R) -> bool:
    return R is _EYE3 or np.array_equal(R, _EYE3)


def _to_local(s_origin, s_rot, p, d):
    if _is_identity(s_rot):  # untilted frame: a translation only
        return p - s_origin, d
    pl = (p - s_origin) @ s_rot  # R^T (p - o) via row vectors
    dl = d @ s_rot
    return pl, dl


def _to_global(s_origin, s_rot, pl, dl):
    if _is_identity(s_rot):
        return pl + s_origin, dl
    return pl @ s_rot.T + s_origin, dl @ s_rot.T


def _is_pure_conic(shape: Shape) -> TypeGuard["Conicoid"]:
    return type(shape) is Conicoid and not shape.even and not shape.odd


#: Cosine to the axis (along the travel) below which a ray is steep: it runs
#: across the axis or against it, as those of a field of 90 degrees or more do
#: at the first surface. Its point on the surface cannot be found from where it
#: crosses the vertex plane, which it does far away, never, or beyond the
#: surface (_steep_root).
STEEP_COSINE = 0.01
#: A ray of an ordinary field is taken as steep only down to this cosine (60
#: degrees against the axis): beyond, the surface has been turned to face away
#: from the light, and is met from behind.
STEEP_TURNED = -0.5
#: A ray of a wide field reaches a plane only if its cosine to the axis is
#: above this; one that runs along the plane or against the axis does not.
ALONG_PLANE = 1e-9


def _steep(dz, wide, travel):
    """Which rays (z directions dz in the surface's frame) are steep where the
    light travels along ``travel`` z; ``wide``: those that start out steep."""
    c = dz * travel
    return (c < STEEP_COSINE) & (wide | (c > STEEP_TURNED))


def _conic_steep_root(c: float, k: float, p, d, travel: float):
    """
    Distance from p along the unit direction d to the point where a steep ray
    passes a conic from the side the light comes from to the other, or NaN.

    Measured from the ray's nearest point to the vertex. Of the two points
    where a line meets a sphere, one is on the way in and one on the way out:
    the ray's direction along the normal (-cx, -cy, 1 - c(1+k)z) tells them
    apart, wherever they lie on the surface.
    """
    m = -(p[0] * d[0] + p[1] * d[1] + p[2] * d[2])
    x, y, z = p[0] + m * d[0], p[1] + m * d[1], p[2] + m * d[2]
    k1 = 1.0 + k
    A = c * (d[0] * d[0] + d[1] * d[1]) + c * k1 * d[2] * d[2]
    B = c * (x * d[0] + y * d[1]) + c * k1 * z * d[2] - d[2]
    C = c * (x * x + y * y) + c * k1 * z * z - 2.0 * z
    disc = B * B - A * C
    if not disc >= 0.0:
        return math.nan
    # A t + B = -(d . normal) = -travel sqrt(disc), by its stable form
    s = travel * math.sqrt(disc)
    if B * s > 0.0:
        t = (-B - s) / A if A != 0.0 else math.nan
    else:
        t = C / (s - B) if s != B else math.nan
    if not math.isfinite(t):
        return math.nan
    x, y, z = x + t * d[0], y + t * d[1], z + t * d[2]
    # only the vertex's own half of a sphere is the surface
    if 1.0 - c * k1 * z <= 0.0 or 1.0 - k1 * c * c * (x * x + y * y) < 0.0:
        return math.nan
    return m + t


def _steep_root(shape: Shape, p, d, travel: float) -> float:
    """Distance along a steep ray to the point where it passes the surface in
    the sense the light travels, or NaN (see _conic_steep_root)."""
    if _is_pure_conic(shape):
        return _conic_steep_root(shape.c, shape.k, p, d, travel)

    def f(t):
        return (p[2] + t * d[2]) - float(
            shape.sag(np.array([p[0] + t * d[0]]), np.array([p[1] + t * d[1]]))[0]
        )

    def polish(t):
        """Newton's method on the whole sag; NaN unless it ends on the surface,
        passing it the right way."""
        for _ in range(30):
            if not math.isfinite(t):
                return math.nan
            gx, gy = shape.grad(
                np.array([p[0] + t * d[0]]), np.array([p[1] + t * d[1]])
            )
            df = d[2] - float(gx[0]) * d[0] - float(gy[0]) * d[1]
            if not abs(df) > 1e-300:
                return math.nan
            step = f(t) / df
            t -= step
            if abs(step) < 1e-15:
                break
        return t if abs(f(t)) < 1e-9 and df * travel > 0.0 else math.nan

    c, k = shape.conic_base()
    t = polish(_conic_steep_root(c, k, p, d, travel) if c != 0.0 else math.nan)
    if not math.isnan(t):
        return t
    # far from its base conic: the first passage the right way about the ray's
    # nearest point to the vertex, as far on either side as the ray has come
    m = -(p[0] * d[0] + p[1] * d[1] + p[2] * d[2])
    half = abs(m) + 2.0 * math.sqrt(sum((p[i] + m * d[i]) ** 2 for i in range(3)))
    h = 2.0 * half / STEEP_SCAN_STEPS
    before = f(m - half) * travel
    for i in range(1, STEEP_SCAN_STEPS + 1):
        after = f(m - half + i * h) * travel
        if before < 0.0 <= after:
            lo, hi = m - half + (i - 1) * h, m - half + i * h
            for _ in range(BRACKET_BISECT_STEPS):
                mid = 0.5 * (lo + hi)
                if f(mid) * travel < 0.0:
                    lo = mid
                else:
                    hi = mid
            t = polish(0.5 * (lo + hi))
            if not math.isnan(t):
                return t
        before = after
    return math.nan


def _intersect(shape: Shape, p, d, travel: float, wide):
    """Intersect rays (local frame) with a shape; returns (t, point, ok).
    ``travel`` is the sense of z the light travels in before the surface and
    ``wide`` marks rays of fields of 90 degrees or more (_steep)."""
    t, pt, ok = _intersect_ahead(shape, p, d)
    flat = shape.conic_base()[0] == 0.0 and _is_pure_conic(shape)
    for i in np.flatnonzero(_steep(d[:, 2], wide, travel)):
        if flat:  # met once: a ray against the axis meets it from behind
            ok[i] &= d[i, 2] * travel > ALONG_PLANE or not wide[i]
            continue
        t[i] = _steep_root(shape, p[i], d[i], travel)
        pt[i] = p[i] + t[i] * d[i]
        ok[i] = np.isfinite(t[i])
    return t, pt, ok


def _intersect_ahead(shape: Shape, p, d):
    """_intersect for rays that travel along the axis, more or less: the root
    nearest to where they cross the vertex plane."""
    if _is_pure_conic(shape):
        return _intersect_conic(shape.c, shape.k, p, d)
    c, k = shape.conic_base()
    # Move to the vertex plane first.
    with np.errstate(divide="ignore", invalid="ignore"):
        t0 = -p[:, 2] / d[:, 2]
    q = p + t0[:, None] * d
    ok = np.isfinite(t0)
    x, y = q[:, 0], q[:, 1]
    dx, dy, dz = d[:, 0], d[:, 1], d[:, 2]
    if c != 0.0:
        A = c * (dx * dx + dy * dy) + c * (1.0 + k) * dz * dz
        B = 2.0 * (c * (x * dx + y * dy) - dz)
        C = c * (x * x + y * y)
        disc = B * B - 4.0 * A * C
        ok &= disc >= 0
        sq = np.sqrt(np.where(disc >= 0, disc, 0.0))
        denom = B + np.where(B >= 0, 1.0, -1.0) * sq  # stable small root
        with np.errstate(divide="ignore", invalid="ignore"):
            dt = np.where(np.abs(denom) > 0, -2.0 * C / denom, 0.0)
    else:
        dt = np.zeros_like(t0)
    t = t0 + dt
    # Newton refinement for the full sag.
    step = np.zeros_like(t)
    for _ in range(30):
        pt = p + t[:, None] * d
        s = shape.sag(pt[:, 0], pt[:, 1])
        f = pt[:, 2] - s
        gx, gy = shape.grad(pt[:, 0], pt[:, 1])
        df = d[:, 2] - gx * d[:, 0] - gy * d[:, 1]
        with np.errstate(divide="ignore", invalid="ignore"):
            step = np.where(np.abs(df) > 1e-300, f / df, 0.0)
        step = np.where(np.isfinite(step), step, 0.0)
        t = t - step
        if np.nanmax(np.abs(step)) < 1e-15:
            break
    pt = p + t[:, None] * d
    s = shape.sag(pt[:, 0], pt[:, 1])
    ok &= np.isfinite(s) & (np.abs(pt[:, 2] - s) < 1e-9)
    # Newton's method from the base conic can diverge on strongly aspheric
    # surfaces (the base conic far from the surface where the ray meets
    # it). Rays it did not converge for are found by bracketing instead;
    # where it converged nothing changes.
    for i in np.flatnonzero((~ok | (np.abs(step) >= 1e-15)) & np.isfinite(t0)):
        pi, di = p[i], d[i]

        def f(tt, pi=pi, di=di):
            return (pi[2] + tt * di[2]) - float(
                shape.sag(
                    np.array([pi[0] + tt * di[0]]), np.array([pi[1] + tt * di[1]])
                )[0]
            )

        s_q = float(shape.sag(np.array([q[i, 0]]), np.array([q[i, 1]]))[0])
        ti = _bracket_root(
            f, float(t0[i]), _bracket_span(s_q, float(t0[i]), float(di[2]))
        )
        for _ in range(BRACKET_POLISH_STEPS):  # Newton from the bracketed root
            if not math.isfinite(ti):
                break
            hit = pi + ti * di
            hx, hy = np.array([hit[0]]), np.array([hit[1]])
            gx, gy = shape.grad(hx, hy)
            dfi = di[2] - float(gx[0]) * di[0] - float(gy[0]) * di[1]
            fi = hit[2] - float(shape.sag(hx, hy)[0])
            if not (math.isfinite(fi) and abs(dfi) > 1e-300):
                break
            ti -= fi / dfi
            if abs(fi / dfi) < 1e-15:
                break
        if math.isfinite(ti):
            hit = pi + ti * di
            sh = float(shape.sag(np.array([hit[0]]), np.array([hit[1]]))[0])
            if math.isfinite(sh) and abs(hit[2] - sh) < 1e-9:
                t[i], pt[i], ok[i] = ti, hit, True
    return t, pt, ok


#: Samples along the ray and bisection steps of the bracketing fallback in
#: ``_intersect`` (the compiled trace uses the same, step for step).
BRACKET_SCAN_STEPS = 64
BRACKET_BISECT_STEPS = 60
BRACKET_POLISH_STEPS = 5
#: Steps in which a steep ray is searched for a surface far from its base conic.
STEEP_SCAN_STEPS = 256


def _bracket_span(s_q: float, t0: float, dz: float) -> float:
    """Half-width of the interval searched about the vertex-plane crossing
    t0: twice the sag where the ray crosses the vertex plane, along the ray."""
    if math.isfinite(s_q) and abs(dz) > 1e-12:
        return (2.0 * abs(s_q) + 1e-12) / abs(dz)
    return abs(t0) + 1e-12


def _bracket_root(f, t0: float, span: float) -> float:
    """The first root of f(t) (z of the ray minus the sag) along the ray
    within span of t0: ahead of the ray's start if there is one, else the
    nearest behind it (see trace_bundle). NaN when there is none."""
    lo, hi = t0 - span, t0 + span
    t = _first_root(f, max(0.0, lo), hi) if hi > 0 else math.nan
    if math.isnan(t) and lo < 0:
        t = _first_root(f, min(0.0, hi), lo)
    return t


def _first_root(f, ta: float, tb: float) -> float:
    """The first root of f from ta towards tb: the first sign change among
    equal steps, then bisection. NaN when there is none."""
    h = (tb - ta) / BRACKET_SCAN_STEPS
    fa = f(ta)
    for k in range(1, BRACKET_SCAN_STEPS + 1):
        fk = f(ta + k * h)
        if math.isfinite(fa) and math.isfinite(fk) and (fa < 0.0) != (fk < 0.0):
            lo, hi, flo = ta + (k - 1) * h, ta + k * h, fa
            for _ in range(BRACKET_BISECT_STEPS):
                mid = 0.5 * (lo + hi)
                fm = f(mid)
                if not math.isfinite(fm):
                    return math.nan
                if (fm < 0.0) == (flo < 0.0):
                    lo, flo = mid, fm
                else:
                    hi = mid
            return 0.5 * (lo + hi)
        fa = fk
    return math.nan


def _intersect_conic(c: float, k: float, p, d):
    """
    Exact intersection with a sphere or conic, c(x^2 + y^2) + c(1+k) z^2 = 2z
    (the vertex branch), by the numerically stable small root of the
    quadratic in the distance from the vertex plane. No iteration needed.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        t0 = -p[:, 2] / d[:, 2]
    ok = np.isfinite(t0)
    q = p + t0[:, None] * d
    if c == 0.0:
        return t0, q, ok
    x, y = q[:, 0], q[:, 1]
    dx, dy, dz = d[:, 0], d[:, 1], d[:, 2]
    A = c * (dx * dx + dy * dy) + c * (1.0 + k) * dz * dz
    B = 2.0 * (c * (x * dx + y * dy) - dz)
    C = c * (x * x + y * y)
    disc = B * B - 4.0 * A * C
    ok &= disc >= 0
    sq = np.sqrt(np.where(disc >= 0, disc, 0.0))
    denom = B + np.where(B >= 0, 1.0, -1.0) * sq
    with np.errstate(divide="ignore", invalid="ignore"):
        dt = np.where(np.abs(denom) > 0, -2.0 * C / denom, 0.0)
    t = t0 + dt
    pt = q + dt[:, None] * d
    # beyond the conic's extent (e.g. past a hemisphere's rim) the vertex
    # branch does not exist: the sag argument 1 - (1+k)c^2 r^2 must be >= 0
    r2 = pt[:, 0] ** 2 + pt[:, 1] ** 2
    ok &= (1.0 - (1.0 + k) * c * c * r2 >= 0) & np.isfinite(t)
    return t, pt, ok


def _normals(shape: Shape, pt):
    if _is_pure_conic(shape):
        # gradient of z - sag for the conic: proportional to
        # (-c x, -c y, 1 - c (1+k) z)
        c, k = shape.c, shape.k
        nrm = np.empty_like(pt)
        nrm[:, 0] = -c * pt[:, 0]
        nrm[:, 1] = -c * pt[:, 1]
        nrm[:, 2] = 1.0 - c * (1.0 + k) * pt[:, 2]
        nrm /= np.sqrt(np.sum(nrm * nrm, axis=1))[:, None]
        return nrm
    gx, gy = shape.grad(pt[:, 0], pt[:, 1])
    nrm = np.stack([-gx, -gy, np.ones_like(gx)], axis=1)
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    return nrm


def trace_bundle(
    seq: Sequence, p0: np.ndarray, d0: np.ndarray, clip: bool = True
) -> RayBundle:
    """
    Trace rays exactly through the sequence to the image plane.

    Args:
        seq: Surface sequence.
        p0: (N, 3) start points (global).
        d0: (N, 3) start directions (global, unit; +z, or for fields of 90
            degrees or more across or against it: see _steep).
        clip: Mark rays outside any surface's semi-aperture as vignetted.

    Where two surfaces cross inside the beam, the next surface lies behind
    the last one for the rays outside the crossing. They are followed back
    to it, and that path counts negatively, as in other sequential programs:
    the prescription is traced as written, whether or not it can be made.
    """
    s_wavelength_holder[0] = seq.wavelength
    from . import _fasttrace

    if len(p0) and _fasttrace.supports(seq):
        return RayBundle(*_fasttrace.trace(seq, p0, d0, clip))
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        return _trace_bundle(seq, p0, d0, clip)


def _ideal_object_distances(seq) -> dict:
    """For each ideal lens, the axial distance from its paraxial object point
    to the lens measured along the direction of travel (positive = real
    object before the lens, inf = collimated input)."""
    ideal = [i for i, s in enumerate(seq.surfaces) if s.kind == "ideal"]
    if not ideal:
        return {}
    if seq.object_infinite:
        pr = paraxial_trace(seq, 1.0, 0.0)
    else:
        y1, u0 = _ray_at_first_surface_from_object(seq, 0.0, 1e-3)
        pr = paraxial_trace(seq, y1, u0)
    idx = signed_indices(seq)
    span = max(abs(seq.surfaces[-1].z - seq.surfaces[0].z), 1e-3)
    out = {}
    for i in ideal:
        nu, y = pr.nu_before[i], pr.y[i]
        scale = max(np.max(np.abs(pr.u_before)), np.max(np.abs(pr.y)) / span)
        if abs(nu) <= 1e-12 * scale * abs(idx[i][0]):
            out[i] = math.inf
        else:
            out[i] = y * abs(idx[i][0]) / nu
    return out


def _signed_len(a, b, travel):
    """Length from a to b, negative when b lies behind a along the travel."""
    v = b - a
    return np.linalg.norm(v, axis=1) * np.where(v[:, 2] * travel >= 0, 1.0, -1.0)


def _ideal_lens_opl(hit, d_in, d_out, f, L, travel):
    """
    Optical path an ideal lens adds (per unit index), local frame with the
    lens at z = 0. P is the ray's object point (on the incoming line, axial
    distance L before the lens), P' its Gaussian image (axial distance L'
    after, 1/L' = 1/f - 1/L). The added path makes P -> X -> P' equal to
    P -> O -> P' (O the vertex); points at infinity use the plane-wave limit.
    """
    X = np.stack([hit[:, 0], hit[:, 1], np.zeros(len(hit))], axis=1)
    O = np.zeros_like(X)
    if math.isinf(L):
        inc = -np.sum(X * d_in, axis=1)
    else:
        P = X - d_in * (L / np.abs(d_in[:, 2]))[:, None]
        inc = _signed_len(P, O, travel) - _signed_len(P, X, travel)
    inv_lp = 1.0 / f - (0.0 if math.isinf(L) else 1.0 / L)
    if abs(inv_lp) * abs(f) < 1e-12:
        out = np.sum(X * d_out, axis=1)
    else:
        Lp = 1.0 / inv_lp
        Pp = X + d_out * (Lp / np.abs(d_out[:, 2]))[:, None]
        out = _signed_len(O, Pp, travel) - _signed_len(X, Pp, travel)
    return inc + out


def _inside_aperture(s: "Surface", x, y, r):
    """Which local hit points (x, y; r = hypot) pass the surface's clear
    aperture: its circle, obscuration and rectangle or ellipse."""
    ok = np.ones(np.shape(r), dtype=bool)
    if s.semi_aperture is not None:
        ok &= r <= s.semi_aperture * (1 + 1e-9) + 1e-12
    if s.obscuration:
        ok &= r >= s.obscuration * (1 - 1e-9)
    if s.aperture_xy is not None:
        kind, hx, hy = s.aperture_xy
        tol = 1 + 1e-9
        if kind == "rectangular":
            ok &= (np.abs(x) <= hx * tol) & (np.abs(y) <= hy * tol)
        else:
            ok &= (x / hx) ** 2 + (y / hy) ** 2 <= tol * tol
    return ok


def _trace_bundle(seq, p0, d0, clip):
    p = np.array(p0, dtype=float)
    d = np.array(d0, dtype=float)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    N = p.shape[0]
    M = len(seq.surfaces)
    pts = np.zeros((N, M + 2, 3))
    pts[:, 0] = p
    opl = np.zeros(N)
    sopl = np.zeros((N, M + 1))
    valid = np.ones(N, dtype=bool)
    n_cur = seq.surfaces[0].n_before
    lam = seq.wavelength
    ideal_L = _ideal_object_distances(seq)
    wide = d[:, 2] < STEEP_COSINE

    for i, s in enumerate(seq.surfaces):
        # the sense in which the light arrives
        along = -s.direction if s.kind == "reflect" else s.direction
        pl, dl = _to_local(s.origin, s.rotation, p, d)
        if s.kind in ("ideal", "stop", "dummy"):
            with np.errstate(divide="ignore", invalid="ignore"):
                t = -pl[:, 2] / dl[:, 2]
            hit = pl + t[:, None] * dl
            # a ray of a wide field that runs against the axis comes to a
            # plane from behind
            ok = np.isfinite(t) & ~(wide & (dl[:, 2] * along <= ALONG_PLANE))
        else:
            t, hit, ok = _intersect(s.shape, pl, dl, along, wide)
        # t is negative where the surface lies behind the last one (the two
        # cross inside the beam): the ray is followed back to it
        ok &= np.isfinite(t)
        valid &= ok
        hit = np.where(ok[:, None], hit, pl)
        t = np.where(ok, t, 0.0)
        opl = opl + n_cur * t
        r = np.hypot(hit[:, 0], hit[:, 1])
        if clip:
            valid &= _inside_aperture(s, hit[:, 0], hit[:, 1], r)

        travel = np.sign(dl[:, 2])
        if s.kind == "ideal":
            f = s.focal_length
            if math.isfinite(f):
                tx = dl[:, 0] / np.abs(dl[:, 2])
                ty = dl[:, 1] / np.abs(dl[:, 2])
                tx2 = tx - hit[:, 0] / f
                ty2 = ty - hit[:, 1] / f
                dn = np.stack([tx2, ty2, travel], axis=1)
                d_out = dn / np.linalg.norm(dn, axis=1, keepdims=True)
                tr = float(np.median(travel)) if N else 1.0
                opl = opl + n_cur * _ideal_lens_opl(
                    hit, dl, d_out, f, ideal_L.get(i, math.inf), tr
                )
                dl = d_out
        elif s.kind == "reflect":
            nrm = _normals(s.shape, hit)
            dot = np.sum(dl * nrm, axis=1)
            dl = dl - 2.0 * dot[:, None] * nrm
        elif s.kind == "refract":
            n1, n2 = s.n_before, s.n_after
            if s.phase is not None:
                coeffs, order = s.phase
                rr = r
                dphi = np.zeros(N)
                for j, cj in enumerate(coeffs):
                    pw = 2 * (j + 1)
                    dphi = dphi + pw * cj * rr ** (pw - 1)
                    opl = opl + order * lam / (2 * math.pi) * cj * rr**pw
                with np.errstate(invalid="ignore", divide="ignore"):
                    gx = np.where(
                        rr > 0, dphi * hit[:, 0] / np.where(rr > 0, rr, 1), 0.0
                    )
                    gy = np.where(
                        rr > 0, dphi * hit[:, 1] / np.where(rr > 0, rr, 1), 0.0
                    )
                # The phase adds (m lambda / 2 pi) grad(phi) to the
                # tangential component of n d (Welford's grating equation on
                # a curved surface); the normal component follows from |n' d'|.
                nrm = _normals(s.shape, hit)
                nrm = np.where(
                    np.sum(dl * nrm, axis=1)[:, None] < 0, -nrm, nrm
                )  # along the travel
                g = order * lam / (2 * math.pi)
                kv = n1 * dl + np.stack([g * gx, g * gy, np.zeros(N)], axis=1)
                kt = kv - np.sum(kv * nrm, axis=1)[:, None] * nrm
                kn2 = n2 * n2 - np.sum(kt * kt, axis=1)
                valid &= kn2 >= 0
                dl = (kt + np.sqrt(np.clip(kn2, 0, None))[:, None] * nrm) / n2
            else:
                nrm = _normals(s.shape, hit)
                cos_i = np.sum(dl * nrm, axis=1)
                nrm = np.where(cos_i[:, None] < 0, -nrm, nrm)
                cos_i = np.abs(cos_i)
                mu = n1 / n2
                rad = 1.0 - mu * mu * (1.0 - cos_i * cos_i)
                valid &= rad >= 0
                cos_t = np.sqrt(np.clip(rad, 0, None))
                dl = mu * dl + (cos_t - mu * cos_i)[:, None] * nrm
            n_cur = n2
        p, d = _to_global(s.origin, s.rotation, hit, dl)
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        pts[:, i + 1] = p
        sopl[:, i] = opl
        if s.kind != "refract":
            n_cur = s.n_after

    # Image plane (perpendicular to the final local axis).
    o, Rm = seq.image_origin, seq.image_rotation
    pl, dl = _to_local(o, Rm, p, d)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = -pl[:, 2] / dl[:, 2]
    ok = np.isfinite(t)
    valid &= ok
    t = np.where(ok, t, 0.0)
    img_l = pl + t[:, None] * dl
    opl = opl + n_cur * t
    img, _ = _to_global(o, Rm, img_l, dl)
    pts[:, M + 1] = img
    sopl[:, M] = opl
    return RayBundle(pts, d, opl, valid, img, n_cur, sopl)


# =============================================================================
# Ray generation and aiming
# =============================================================================


def _cross(u, v) -> np.ndarray:
    """Cross product of two 3-vectors (np.cross is slow for single vectors)."""
    return np.array(
        [
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
        ]
    )


def _collimated_frame(fo: FirstOrder, hx: float, hy: float):
    """Direction of the collimated beam of field (hx, hy), and two unit
    vectors e1, e2 along its wavefront."""
    dvec = field_direction(fo.field_angle, hx, hy)
    if abs(fo.field_angle) >= WIDE_FIELD:
        # x and y turned by the least rotation that takes z to the beam: the
        # cross product below vanishes on the y axis at 90 degrees and turns
        # round beyond, and aiming follows the frame from field to field
        dx, dy, dz = dvec
        k = 1.0 / (1.0 + dz)
        return (
            dvec,
            np.array([1.0 - k * dx * dx, -k * dx * dy, -dx]),
            np.array([-k * dx * dy, 1.0 - k * dy * dy, -dy]),
        )
    e1 = _cross((0.0, 1.0, 0.0), dvec)
    e1 /= np.linalg.norm(e1)
    return dvec, e1, _cross(dvec, e1)


def _start_frame(seq: Sequence, fo: FirstOrder, hx: float, hy: float) -> np.ndarray:
    """
    Rows (origin, e1, e2, d) giving the rays of field (hx, hy) (fractions of
    the object height) from two parameters (a, b): for a finite object, rays
    from the origin along a e1 + b e2 + d, so (a, b) are direction tangents;
    at infinity, rays along d from origin + a e1 + b e2, positions on the
    incident wavefront measured from the ray through the centre of the
    paraxial entrance pupil. That origin keeps (a, b) independent of how far
    ahead of the lens the start plane is, so aiming, which extrapolates them
    from field to field, is as well.
    """
    if not seq.object_infinite:
        h = seq.object_height
        return np.vstack([[hx * h, hy * h, seq.object_z], np.eye(3)])
    dvec, e1, e2 = _collimated_frame(fo, hx, hy)
    z_ref = seq.surfaces[0].z - _start_offset(seq, fo)
    # points on the plane through (0,0,z_ref) perpendicular to dvec, moved
    # back along dvec when, at wide angles, that plane would cut into the
    # lens (see _start_setback)
    ep_z = _entrance_pupil_plane(seq, fo)
    back = _start_setback(seq, fo, dvec, z_ref)
    origin = np.array([0.0, 0.0, ep_z])
    origin -= ((ep_z - z_ref) * dvec[2] + back) * dvec
    return np.stack([origin, e1, e2, dvec])


def _frame_rays(frames: np.ndarray, infinite: bool, a, b):
    """Start points and unit directions of the rays (a, b), each in its own
    frame (see _start_frame)."""
    across = a[:, None] * frames[:, 1] + b[:, None] * frames[:, 2]
    if infinite:
        return frames[:, 0] + across, frames[:, 3].copy()
    d = across + frames[:, 3]
    return frames[:, 0].copy(), d / np.linalg.norm(d, axis=1, keepdims=True)


def _start_rays(seq: Sequence, fo: FirstOrder, hx: float, hy: float, a, b):
    """Start points and directions of the rays (a, b) of field (hx, hy)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    frame = _start_frame(seq, fo, hx, hy)
    frames = np.broadcast_to(frame, (a.size, 4, 3))
    return _frame_rays(frames, seq.object_infinite, a, b)


#: Half-width allowed for the beam at a surface whose aperture is unlimited,
#: over the paraxial one (marginal plus chief ray height).
_BEAM_MARGIN = 1.5


def _entrance_pupil_plane(seq: Sequence, fo: FirstOrder) -> float:
    """z of the paraxial entrance pupil, or of the stop if it is at infinity."""
    ep_z = fo.entrance_pupil_z
    return ep_z if math.isfinite(ep_z) else seq.surfaces[seq.stop_index].z


def _start_span(seq: Sequence, fo: FirstOrder) -> float:
    """The largest semi-aperture of the lens. A surface with an unlimited
    aperture (lens_data's placeholder, while the clear apertures are not
    known) counts with the beam's own size there."""
    span = 1e-3
    for i, s in enumerate(seq.surfaces):
        semi = s.semi_aperture or 0.0
        if math.isinf(semi):
            semi = _BEAM_MARGIN * (abs(fo.marginal.y[i]) + abs(fo.chief.y[i]))
        span = max(span, float(semi))
    return span


def _start_offset(seq: Sequence, fo: FirstOrder) -> float:
    return 2.0 * _start_span(seq, fo)


def _start_setback(seq: Sequence, fo: FirstOrder, dvec, z_ref: float) -> float:
    """
    How far to move the start plane of a collimated beam (perpendicular to
    dvec through (0, 0, z_ref)) back along -dvec so that it clears the
    lens. The plane sits two semi-apertures (the largest) ahead of the
    first vertex, so it clears the cylinder of the apertures behind that
    vertex while tan(theta) <= 2 (63.4 deg off axis): it is left alone
    there, for every lens. Beyond, it would cut through the lens and
    start rays inside it, and it is moved back generously, clear of a
    cylinder of radius 4 (semi-aperture + length to the stop), because
    rays aimed at wide fields can meet the front surface well outside the
    apertures sized for the nominal field. All rays of a field share the
    plane, so the setback adds the same optical path to each of them.
    """
    span = _start_span(seq, fo)
    z_lo = seq.surfaces[0].z
    depth = z_lo - z_ref  # 2 span
    cos_t = float(dvec[2])
    sin_t = math.hypot(float(dvec[0]), float(dvec[1]))
    if span * sin_t <= depth * cos_t:
        return 0.0
    z_hi = max([z_lo] + [s.z for s in seq.surfaces[: seq.stop_index + 1]])
    lateral = 4.0 * (span + z_hi - z_lo)
    if cos_t < 0:  # from behind: clear the far end of that cylinder instead
        return lateral * sin_t - (z_hi + span - z_ref) * cos_t
    # clear the points (lateral, z_lo - span): one semi-aperture of sag ahead
    return lateral * sin_t - (depth - span) * cos_t


def _stop_coords(seq: Sequence, p0, d0):
    """Local (x, y) where rays cross the stop surface."""
    sub = getattr(seq, "_stop_sub", None)
    if sub is None:
        sub = _stop_sequence(seq)
        try:
            seq._stop_sub = sub
        except AttributeError:  # pragma: no cover
            pass
    b = trace_bundle(sub, p0, d0, clip=False)
    s = seq.surfaces[seq.stop_index]
    pl = (b.points[:, seq.stop_index + 1] - s.origin) @ s.rotation
    return pl[:, 0], pl[:, 1], b.valid


def _stop_sequence(seq: Sequence) -> Sequence:
    """The sequence up to and including the stop (cached by _stop_coords)."""
    return sequence_through(seq, seq.stop_index)


def sequence_through(seq: Sequence, k: int) -> Sequence:
    """The sequence up to and including surface ``k``, its image plane at
    that surface's vertex: a bundle traced through it has the rays' directions
    after the surface."""
    return Sequence(
        seq.surfaces[: k + 1],
        seq.wavelength,
        seq.object_z,
        seq.object_height,
        seq.object_infinite,
        seq.image_z,
        seq.surfaces[k].origin,
        seq.surfaces[k].rotation,
        1,
        seq.n_object,
        seq.n_image,
        seq.stop_index,
        seq.object_angle,
    )


def aim_rays(
    seq: Sequence,
    fo: FirstOrder,
    hx: float,
    hy: float,
    px: np.ndarray,
    py: np.ndarray,
    iterations: int = 12,
):
    """
    Starting rays for field (hx, hy) that cross the real stop at
    (px, py) * stop radius. Returns (p0, d0, converged).
    """
    return aim_fields(seq, fo, [(hx, hy)], [px], [py], iterations)


def aim_fields(seq: Sequence, fo: FirstOrder, fields, px, py, iterations: int = 12):
    """
    aim_rays for several fields [(hx, hy), ...] in one call, each with its
    own arrays of stop points in the lists px and py. Returns (p0, d0,
    converged) for the rays of all the fields, one field after the other.

    Newton iteration from the paraxial entrance pupil; rays it does not
    converge (strong pupil aberration at wide angles), or on the way to which
    it strays (_newton_aim), are found again by continuation from the chief
    ray (_aim_by_continuation). A lens that folds the beam over has several
    rays through one stop point; the one meant is on the axis's side of every
    fold.
    """
    points = [
        np.broadcast_arrays(np.atleast_1d(x), np.atleast_1d(y)) for x, y in zip(px, py)
    ]
    rs = fo.stop_semi_diameter
    infinite = seq.object_infinite
    ep_z, ep_r = fo.entrance_pupil_z, fo.entrance_pupil_semi_diameter
    frames = np.array([_start_frame(seq, fo, hx, hy) for hx, hy in fields])

    # Paraxial initial guess: aim at the paraxial entrance pupil.
    guesses = []
    for (hx, hy), (x, y), (_, e1, e2, _) in zip(fields, points, frames):
        if infinite:
            a = ep_r * (x * e1[0] + y * e1[1])
            b = ep_r * (x * e2[0] + y * e2[1])
        elif math.isfinite(ep_z) and abs(ep_z - seq.object_z) > 1e-12:
            dz = ep_z - seq.object_z
            a = (x * ep_r - hx * seq.object_height) / dz
            b = (y * ep_r - hy * seq.object_height) / dz
        else:
            um = fo.marginal.u_object_space
            a = x * um + hx * fo.chief.u_object_space
            b = y * um + hy * fo.chief.u_object_space
        guesses.append((a, b))
    a, b = (np.concatenate(g).astype(float) for g in zip(*guesses))
    tx, ty = (np.concatenate(p) * rs for p in zip(*points))
    which = np.repeat(np.arange(len(fields)), [x.size for x, _ in points])
    scale = ep_r if infinite else ep_r / max(abs(ep_z - seq.object_z), 1e-12)
    h = 1e-6 * max(scale, 1e-12)

    # Achievable accuracy is limited by round-off in the absolute coordinates
    # of the traced rays. Those of an object at infinity start just ahead of
    # the first surface (_start_frame), however far away the object is placed,
    # so its distance (FAR_OBJECT, 1e6 m) must not set the tolerance.
    start = np.abs(_frame_rays(frames[which], infinite, a, b)[0]).max(axis=1)
    size = np.full(len(fields), max(1.0, *(abs(s.z) for s in seq.surfaces)))
    np.maximum.at(size, which, start)
    tol = np.maximum(1e-10 * max(rs, 1e-6), 64.0 * np.finfo(float).eps * size)

    from . import _fasttrace

    side = _axis_side(seq, fo, h)
    newton = _fasttrace.aim if _fasttrace.supports(seq) else _newton_aim
    converged = newton(
        seq, infinite, frames, which, tx, ty, h, tol, side, iterations, a, b
    )
    # Strong pupil aberration (fisheye and wide-angle lenses): the real
    # entrance pupil has left the paraxial one far behind, and the band of
    # start points whose rays get through to the stop at all can be narrower
    # than Newton's first steps. Rays the plain iteration missed or strayed
    # on are found again by continuation from the chief ray.
    for k in np.unique(which[~converged]):
        idx = np.flatnonzero(~converged & (which == k))
        hx, hy = fields[k]
        ra, rb, rc = _aim_by_continuation(seq, fo, hx, hy, tx[idx], ty[idx], h, tol[k])
        a[idx[rc]], b[idx[rc]] = ra[rc], rb[rc]
        converged[idx[rc]] = True
    p0, d0 = _frame_rays(frames[which], infinite, a, b)
    return p0, d0, converged


#: Newton's method is kept only while each step at least halves the miss, as
#: it does near the solution it started towards; below STRAY_FLOOR times the
#: tolerance, round-off may keep it from doing so.
STRAY_RATIO = 0.5
STRAY_FLOOR = 1e3


def _axis_side(seq, fo, h) -> float:
    """
    Sign of the determinant of the map from starting rays to stop points at
    the axis (0 if its ray cannot be traced). A fold of the beam turns it
    over, so an aimed ray of the other sign is not the pupil's.
    """
    if seq._axis_side is None:
        # about the axis of a centred lens the map is one scale in x and y
        seq._axis_side = 1.0 if _centred(seq) else _traced_axis_side(seq, fo, h)
    return seq._axis_side


def _centred(seq) -> bool:
    """Whether the lens is rotationally symmetric about the z axis."""
    return all(
        s.shape.rotationally_symmetric
        and s.origin[0] == 0.0
        and s.origin[1] == 0.0
        and np.array_equal(s.rotation, np.eye(3))
        for s in seq.surfaces
    )


def _traced_axis_side(seq, fo, h) -> float:
    a, b = _paraxial_chief_guess(seq, fo, 0.0, 0.0)
    _, _, ok, J = _aim_eval(seq, fo, 0.0, 0.0, np.array([a]), np.array([b]), h)
    return float(np.sign(_det(J)[0])) if ok[0] else 0.0


def _det(J):
    return J[0] * J[3] - J[1] * J[2]


def _newton_aim(seq, infinite, frames, which, tx, ty, h, tol, side, iterations, a, b):
    """
    Newton iteration on (a, b), in place, until each ray crosses the stop
    within tol of (tx, ty); returns which rays did. Ray i belongs to the
    field which[i], whose frame and tolerance it uses.

    Each iteration traces the base rays and the two finite-difference offsets
    in one batch, so when a ray has converged its next step is already known:
    it is taken, which leaves round-off, and the ray is traced no more.

    A ray strays, and is given up, when it does not reach the stop, when it
    crosses a fold (_axis_side) or when a step does not halve its miss: it
    may then converge to a ray that is not the pupil's.
    """
    converged = np.zeros(a.size, dtype=bool)
    active = np.arange(a.size)
    last = np.full(a.size, np.inf)
    for _ in range(iterations):
        m = active.size
        if m == 0:
            break
        aa, bb = a[active], b[active]
        P, D = _frame_rays(
            frames[np.tile(which[active], 3)],
            infinite,
            np.concatenate([aa, aa + h, aa]),
            np.concatenate([bb, bb, bb + h]),
        )
        X, Y, OK = _stop_coords(seq, P, D)
        x, y, ok = X[:m], Y[:m], OK[:m]
        ex, ey = x - tx[active], y - ty[active]
        miss = np.hypot(ex, ey)
        goal = tol[which[active]]
        J = np.stack(
            [X[m : 2 * m] - x, X[2 * m :] - x, Y[m : 2 * m] - y, Y[2 * m :] - y]
        )
        known = OK[m : 2 * m] & OK[2 * m :]  # the offsets give the derivative
        turned = known & (_det(J) * side < 0)
        conv = ok & (miss < goal) & ~turned
        converged[active] = conv
        slow = (miss > STRAY_RATIO * last[active]) & (miss > STRAY_FLOOR * goal)
        stray = ~conv & (~ok | ~known | turned | slow)
        last[active] = miss
        da, db, _ = _solve2(J / h, ex, ey)
        step = known & ~stray
        a[active[step]] -= da[step]
        b[active[step]] -= db[step]
        active = active[~conv & ~stray]
    return converged


def _aim_eval(seq, fo, hx, hy, a, b, h):
    """Stop coordinates of the rays (a, b) of field (hx, hy) and their
    finite-difference Jacobian d(x, y)/d(a, b)."""
    m = a.size
    P, D = _start_rays(
        seq, fo, hx, hy, np.concatenate([a, a + h, a]), np.concatenate([b, b, b + h])
    )
    X, Y, OK = _stop_coords(seq, P, D)
    x, y = X[:m], Y[:m]
    J = np.stack(
        [
            (X[m : 2 * m] - x) / h,
            (X[2 * m :] - x) / h,
            (Y[m : 2 * m] - y) / h,
            (Y[2 * m :] - y) / h,
        ]
    )
    ok = OK[:m] & OK[m : 2 * m] & OK[2 * m :] & np.isfinite(J).all(axis=0)
    return x, y, ok, J


def _solve2(J, ex, ey):
    """(da, db, good) solving J (da, db) = (ex, ey) per ray (J rows: J11 J12
    J21 J22); good is False, and the step zero, where J is singular."""
    det = J[0] * J[3] - J[1] * J[2]
    with np.errstate(divide="ignore", invalid="ignore"):
        da = (J[3] * ex - J[1] * ey) / det
        db = (-J[2] * ex + J[0] * ey) / det
    good = np.isfinite(da) & np.isfinite(db) & (det != 0)
    return np.where(good, da, 0.0), np.where(good, db, 0.0), good


def _damped_newton(seq, fo, hx, hy, a, b, tx, ty, h, tol, side, iterations=10):
    """
    Newton iteration on (a, b) so the rays of field (hx, hy) cross the stop
    at (tx, ty), with backtracking: a step is halved until the ray still
    reaches the stop, stays on the axis's side of every fold (_axis_side) and
    lands closer to its target. Returns (a, b, converged, J) with J the
    Jacobian at the final point.
    """
    a, b = a.astype(float).copy(), b.astype(float).copy()
    x, y, ok, J = _aim_eval(seq, fo, hx, hy, a, b, h)
    ok &= _det(J) * side >= 0
    err = np.where(ok, np.hypot(x - tx, y - ty), np.inf)
    alive = ok.copy()
    conv = alive & (err < tol)
    for _ in range(iterations):
        live = np.flatnonzero(alive & ~conv)
        if live.size == 0:
            break
        da, db, good = _solve2(J[:, live], x[live] - tx[live], y[live] - ty[live])
        alive[live[~good]] = False
        live, da, db = live[good], da[good], db[good]
        lam = np.ones(live.size)
        pending = np.arange(live.size)
        for _ in range(8):
            if pending.size == 0:
                break
            k = live[pending]
            na = a[k] - lam[pending] * da[pending]
            nb = b[k] - lam[pending] * db[pending]
            nx, ny, nok, nJ = _aim_eval(seq, fo, hx, hy, na, nb, h)
            nok &= _det(nJ) * side >= 0
            nerr = np.hypot(nx - tx[k], ny - ty[k])
            take = nok & ((nerr < err[k]) | (nerr < tol))
            t = k[take]
            a[t], b[t], x[t], y[t], err[t] = (
                na[take],
                nb[take],
                nx[take],
                ny[take],
                nerr[take],
            )
            J[:, t] = nJ[:, take]
            lam[pending[~take]] *= 0.5
            pending = pending[~take]
        alive[live[pending]] = False  # no step along Newton's direction helps
        conv = alive & (err < tol)
    return a, b, conv, J


def _paraxial_chief_guess(seq, fo, hx, hy):
    """(a, b) aiming the chief ray of field (hx, hy) at the paraxial
    entrance pupil centre (the guess aim_rays starts from)."""
    if seq.object_infinite:
        return 0.0, 0.0  # (a, b) are measured from that ray
    ep_z = fo.entrance_pupil_z
    if math.isfinite(ep_z) and abs(ep_z - seq.object_z) > 1e-12:
        dz = ep_z - seq.object_z
        return -hx * seq.object_height / dz, -hy * seq.object_height / dz
    u = fo.chief.u_object_space
    return hx * u, hy * u


def _aim_chief(seq, fo, hx, hy, h, tol):
    """
    The chief ray of field (hx, hy), found by walking the field up from the
    axis: each field's solution, extrapolated, starts the next, with the
    field step halved whenever the iteration fails and grown when it
    succeeds. Returns (a, b, J) or None.
    """
    zero = np.zeros(1)
    side = _axis_side(seq, fo, h)

    def solve(s, a0, b0):
        start = np.array([a0]), np.array([b0])
        a, b, c, J = _damped_newton(
            seq, fo, s * hx, s * hy, *start, zero, zero, h, tol, side
        )
        return (a[0], b[0], J[:, 0]) if c[0] else None

    # straight from the paraxial guess first
    got = solve(1.0, *_paraxial_chief_guess(seq, fo, hx, hy))
    if got is not None:
        return got
    if seq.object_infinite:
        # equal steps of the field angle
        full = fo.field_angle
        phi = relative_angle(full, math.hypot(hx, hy))

        def scale(t):
            if not phi or abs(full) >= WIDE_FIELD:
                return t
            return math.tan(t * phi) / math.tan(phi)

    else:

        def scale(t):
            return t

    cur = solve(0.0, *_paraxial_chief_guess(seq, fo, 0.0, 0.0))
    if cur is None:
        return None
    t, dt = 0.0, 0.125
    prev: Optional[tuple] = None  # (t, a, b) of the solution before cur
    while t < 1.0:
        tn = min(1.0, t + dt)
        a0, b0 = cur[0], cur[1]
        if prev is not None:  # linear extrapolation along the field
            w = (tn - t) / (t - prev[0])
            a0, b0 = a0 + w * (a0 - prev[1]), b0 + w * (b0 - prev[2])
        got = solve(scale(tn), a0, b0)
        if got is None:
            dt *= 0.5
            if dt < 1e-4:
                return None
            continue
        prev, cur, t = (t, cur[0], cur[1]), got, tn
        dt = min(2.0 * dt, 0.25)
    return cur


def _aim_by_continuation(seq, fo, hx, hy, tx, ty, h, tol):
    """
    Aim rays of field (hx, hy) at stop points (tx, ty) by walking each one
    out from the chief ray: the stop target moves from the centre to
    (tx, ty) in steps that halve on failure and double on success, each
    step predicted from the Jacobian at the last solution. Returns
    (a, b, converged).
    """
    n = tx.size
    a, b, conv = np.zeros(n), np.zeros(n), np.zeros(n, dtype=bool)
    chief = _aim_chief(seq, fo, hx, hy, h, tol)
    if chief is None:
        return a, b, conv
    a[:], b[:] = chief[0], chief[1]
    J = np.tile(chief[2][:, None], (1, n))
    side = _axis_side(seq, fo, h)
    s, ds = np.zeros(n), np.ones(n)
    live = np.ones(n, dtype=bool)
    for _ in range(200):
        k = np.flatnonzero(live)
        if k.size == 0:
            break
        sn = np.minimum(1.0, s[k] + ds[k])
        da, db, good = _solve2(J[:, k], (sn - s[k]) * tx[k], (sn - s[k]) * ty[k])
        na, nb, c, nJ = _damped_newton(
            seq,
            fo,
            hx,
            hy,
            a[k] + da,
            b[k] + db,
            sn * tx[k],
            sn * ty[k],
            h,
            tol,
            side,
            6,
        )
        ok = c & good
        t = k[ok]
        a[t], b[t], s[t], J[:, t] = na[ok], nb[ok], sn[ok], nJ[:, ok]
        ds[t] = np.minimum(2.0 * ds[t], 1.0)
        ds[k[~ok]] *= 0.5
        conv[t[s[t] >= 1.0]] = True
        live &= ~conv & (ds > 1.0 / 64)
    # Polish: the convergence test is loose for an object at infinity (it
    # allows for round-off at the object distance), so a ray can stop
    # anywhere inside it. Further full Newton steps, kept while they
    # improve, take each ray to round-off, so its result does not depend
    # on the path the continuation took.
    k = np.flatnonzero(conv)
    for _ in range(4):
        if k.size == 0:
            break
        x, y, ok, Jk = _aim_eval(seq, fo, hx, hy, a[k], b[k], h)
        da, db, good = _solve2(Jk, x - tx[k], y - ty[k])
        na, nb = a[k] - da, b[k] - db
        nx, ny, nok, _ = _aim_eval(seq, fo, hx, hy, na, nb, h)
        better = (
            good
            & nok
            & (np.hypot(nx - tx[k], ny - ty[k]) < np.hypot(x - tx[k], y - ty[k]))
        )
        a[k[better]], b[k[better]] = na[better], nb[better]
        k = k[better]
    return a, b, conv


def trace_field_rays(
    system: OpticalSystem,
    hx: float,
    hy: float,
    px,
    py,
    wavelength: Optional[float] = None,
    clip: bool = True,
    seq: Optional[Sequence] = None,
    fo: Optional[FirstOrder] = None,
):
    """Aim and trace rays for one field point. Returns (bundle, seq, fo)."""
    if seq is None:
        seq = build_sequence(system, wavelength)
    if fo is None:
        fo = first_order(system, seq=seq)
    p0, d0, conv = aim_rays(seq, fo, hx, hy, px, py)
    b = trace_bundle(seq, p0, d0, clip=clip)
    b.valid &= conv
    return b, seq, fo


def pupil_grid(n: int, shape: str = "square"):
    """Normalised pupil sample coordinates inside the unit circle."""
    if shape == "hexapolar":
        rings = max(1, n)
        xs, ys = [0.0], [0.0]
        for i in range(1, rings + 1):
            rho = i / rings
            m = 6 * i
            th = np.arange(m) * 2 * np.pi / m
            xs.extend(rho * np.cos(th))
            ys.extend(rho * np.sin(th))
        return np.array(xs), np.array(ys)
    g = np.linspace(-1.0, 1.0, n)
    X, Y = np.meshgrid(g, g)
    inside = X**2 + Y**2 <= 1.0 + 1e-12
    return X[inside], Y[inside]


# =============================================================================
# Wavefront (OPD) relative to the exit-pupil reference sphere
# =============================================================================


def chief_reference(system: OpticalSystem, hx: float, hy: float, seq, fo) -> tuple:
    """(image point, direction, optical path) of the chief ray traced without
    clipping, the wavefront reference when an obscuration blocks it."""
    bc, _, _ = trace_field_rays(
        system, hx, hy, np.zeros(1), np.zeros(1), seq=seq, fo=fo, clip=False
    )
    if not bc.valid[0]:
        raise ValueError("The chief ray cannot be traced for this field")
    return bc.image[0].copy(), bc.directions[0].copy(), float(bc.opl[0])


def opd(
    system: OpticalSystem,
    hx: float,
    hy: float,
    px,
    py,
    wavelength: Optional[float] = None,
    seq=None,
    fo=None,
    chief: Optional[tuple] = None,
    clip: bool = True,
):
    """
    Optical path difference W = OPL(chief) - OPL(ray), both measured to the
    reference sphere centred on the chief ray's image-plane point and passing
    through the paraxial exit pupil on the chief ray. When the image is at
    infinity (afocal image space) the reference is a plane wave normal to
    the chief ray.

    ``clip`` False lets rays pass every clear aperture except the stop's
    (as the optimizer traces). ``chief`` is the unclipped chief ray from
    :func:`chief_reference`, used
    when the chief ray itself is blocked (saves retracing it per call).

    Returns (W array in meters, valid mask, bundle).
    """
    if seq is None:
        seq = build_sequence(system, wavelength)
    if fo is None:
        fo = first_order(system, seq=seq)
    px = np.atleast_1d(np.asarray(px, dtype=float))
    py = np.atleast_1d(np.asarray(py, dtype=float))
    allx = np.concatenate([[0.0], px])
    ally = np.concatenate([[0.0], py])
    b, _, _ = trace_field_rays(system, hx, hy, allx, ally, seq=seq, fo=fo, clip=clip)
    if not b.valid[0]:
        # A chief ray stopped by an obscuration still defines the reference
        # (Code V traces the reference ray without clipping).
        ref = chief if chief is not None else chief_reference(system, hx, hy, seq, fo)
        b.image[0], b.directions[0], b.opl[0] = ref
    Q = b.image[0]
    dch = b.directions[0]
    o, Rm = seq.image_origin, seq.image_rotation
    # exit pupil point on the chief ray
    R = math.inf
    s_xp = -1.0
    if math.isfinite(fo.exit_pupil_z) and math.isfinite(fo.image_z):
        ql, dl = _to_local(o, Rm, Q[None, :], dch[None, :])
        # local z of the exit-pupil plane (the image plane is local z = 0)
        s_xp = ((fo.exit_pupil_z - seq.image_z) - ql[0, 2]) / dl[0, 2]
        R = abs(s_xp)
    n_img = b.n_image
    P = b.image
    D = b.directions
    if math.isfinite(R) and R > 0:
        w = P - Q
        bq = np.sum(w * D, axis=1)
        cq = np.sum(w * w, axis=1) - R * R
        disc = bq * bq - cq
        root = np.sqrt(np.where(disc >= 0, disc, np.nan))
        # the sphere point on the exit-pupil side of the image
        s = -bq - root if s_xp < 0 else -bq + root
        opl_sphere = b.opl + n_img * s
    else:
        # plane reference perpendicular to the chief ray through Q
        s = -np.sum((P - Q) * dch, axis=1) / np.sum(D * dch, axis=1)
        opl_sphere = b.opl + n_img * s
    # Sign: W = OPL(chief) - OPL(ray), so that the primary spherical term
    # equals S_I / 8 (Welford's convention).
    W = opl_sphere[0] - opl_sphere
    valid = b.valid & np.isfinite(W)
    return W[1:], valid[1:], b


# =============================================================================
# Seidel sums
# =============================================================================


@dataclass
class SeidelSums:
    per_surface: list  # dicts with S1..S5, CL, CT, label
    S1: float
    S2: float
    S3: float
    S4: float
    S5: float
    CL: float
    CT: float
    nu_image: float  # n'u' of the marginal ray in image space
    lagrange_invariant: float
    unsupported: list  # labels of surfaces with no Seidel description


def seidel_sums(
    system: OpticalSystem, wavelength: Optional[float] = None
) -> SeidelSums:
    """
    Third-order (Seidel) aberration sums from paraxial marginal and chief
    rays (Welford, Aberrations of Optical Systems, 1986, sections 8.2-8.5).

    Sign convention: S_I > 0 is under-corrected spherical aberration for a
    system forming a real image. The wavefront coefficients are
    W040 = S_I/8, W131 = S_II/2, W222 = S_III/2, W220 = (S_III+S_IV)/4,
    W311 = S_V/2.
    """
    seq = build_sequence(system, wavelength)
    fo = first_order(system, seq=seq)
    idx = signed_indices(seq)
    mr, cr = fo.marginal, fo.chief
    H = fo.lagrange_invariant
    rows = []
    tot = dict(S1=0.0, S2=0.0, S3=0.0, S4=0.0, S5=0.0, CL=0.0, CT=0.0)
    unsupported = []
    for i, s in enumerate(seq.surfaces):
        nb, na = idx[i]
        y, yb = mr.y[i], cr.y[i]
        u, ub = mr.u_before[i], cr.u_before[i]
        up = mr.u_after[i]
        row = dict(
            label=s.label, S1=0.0, S2=0.0, S3=0.0, S4=0.0, S5=0.0, CL=0.0, CT=0.0
        )
        if s.kind in ("stop", "dummy"):
            rows.append(row)
            continue
        if s.kind == "ideal":
            # A perfect lens adds no monochromatic aberration; its glass's
            # dispersion gives the thin-lens colour terms y^2 phi/V, y ybar phi/V.
            f = s.focal_length
            if math.isfinite(f):
                phi = 1.0 / f
                row["CL"] = y * y * phi * s.ideal_dispersion
                row["CT"] = y * yb * phi * s.ideal_dispersion
        elif not s.shape.rotationally_symmetric:
            unsupported.append(s.label)
        else:
            c = s.curvature
            A = nb * (u + y * c)
            Ab = nb * (ub + yb * c)
            d_u_n = up / na - u / nb
            d_1_n = 1.0 / na - 1.0 / nb
            S1 = -A * A * y * d_u_n
            S2 = -A * Ab * y * d_u_n
            S3 = -Ab * Ab * y * d_u_n
            S4 = -H * H * c * d_1_n
            # S_V = (Ab/A)(S_III + S_IV), written without the division using
            # u/n = A/n^2 - yc and Ab y - A yb = H:
            S5 = Ab * (
                -Ab * Ab * y * (1.0 / (na * na) - 1.0 / (nb * nb))
                + c * yb * (A * yb + 2.0 * H) * d_1_n
            )
            # Aspheric (conic / polynomial) contribution.
            q4 = s.shape.quartic_excess()
            if q4:
                dS1 = 8.0 * q4 * (na - nb) * y**4
                S1 += dS1
                if y != 0:
                    S2 += dS1 * (yb / y)
                    S3 += dS1 * (yb / y) ** 2
                    S5 += dS1 * (yb / y) ** 3
            # Colour (refraction only; mirrors are achromatic).
            CL = CT = 0.0
            if s.kind == "refract":
                dn_b = s.dn_before * (1 if nb > 0 else -1)
                dn_a = s.dn_after * (1 if na > 0 else -1)
                CL = A * y * (dn_a / na - dn_b / nb)
                CT = Ab * y * (dn_a / na - dn_b / nb)
            if s.phase is not None:
                unsupported.append(s.label)
            row.update(S1=S1, S2=S2, S3=S3, S4=S4, S5=S5, CL=CL, CT=CT)
        for key in tot:
            tot[key] += row[key]
        rows.append(row)
    return SeidelSums(
        rows,
        tot["S1"],
        tot["S2"],
        tot["S3"],
        tot["S4"],
        tot["S5"],
        tot["CL"],
        tot["CT"],
        mr.nu_after[-1],
        H,
        unsupported,
    )


# =============================================================================
# Real-ray focus and image measurements
# =============================================================================


def real_field_foci(
    system: OpticalSystem,
    hy: float,
    delta: float = 1e-3,
    wavelength: Optional[float] = None,
    seq=None,
    fo=None,
):
    """
    Tangential and sagittal foci of the field point (0, hy) from exact
    differential rays about the chief ray (pupil offsets +-delta).

    Returns (z_tangential, z_sagittal) as positions along the local axis,
    measured from the image plane (positive = further along the axis).
    """
    if seq is None:
        seq = build_sequence(system, wavelength)
    if fo is None:
        fo = first_order(system, seq=seq)
    px = np.array([0.0, 0.0, delta])
    py = np.array([delta, -delta, 0.0])
    b, _, _ = trace_field_rays(system, 0.0, hy, px, py, seq=seq, fo=fo, clip=False)
    if not b.valid.all():
        raise ValueError("Differential rays failed for this field")
    o, Rm = seq.image_origin, seq.image_rotation
    P, D = _to_local(o, Rm, b.image, b.directions)
    # tangential: intersection of the two meridional rays in the y-z plane
    m1 = D[0, 1] / D[0, 2]
    m2 = D[1, 1] / D[1, 2]
    zt = (P[1, 1] - P[0, 1]) / (m1 - m2) if m1 != m2 else math.inf
    # sagittal: where the skew ray crosses the meridional plane x = 0
    zs = -P[2, 0] / (D[2, 0] / D[2, 2]) if D[2, 0] != 0 else math.inf
    return zt, zs


def third_order_aberrations(sums: SeidelSums, fo: FirstOrder) -> dict:
    """
    Image-space third-order aberrations from the Seidel sums (Welford ch. 8),
    for the full aperture and full field. Transverse values are y-heights in
    the paraxial image plane; longitudinal values are along the axis from the
    paraxial image (positive = further along the direction of travel).
    """
    nu = sums.nu_image  # n' u'
    n_img = fo.n_image
    if abs(nu) < 1e-300 or not math.isfinite(fo.image_z):
        raise ValueError(
            "Afocal image space: third-order image aberrations undefined "
            "(image at infinity)"
        )
    nuu = nu * nu / n_img  # n' u'^2
    h_img = fo.image_height
    out = {
        "transverse_spherical": sums.S1 / (2.0 * nu),
        "longitudinal_spherical": -sums.S1 / (2.0 * nuu),
        "sagittal_coma": sums.S2 / (2.0 * nu),
        "tangential_coma": 3.0 * sums.S2 / (2.0 * nu),
        "sagittal_field_curvature": -(sums.S3 + sums.S4) / (2.0 * nuu),
        "tangential_field_curvature": -(3.0 * sums.S3 + sums.S4) / (2.0 * nuu),
        "petzval_field_curvature": -sums.S4 / (2.0 * nuu),
        "astigmatism": -(2.0 * sums.S3) / (2.0 * nuu),
        "distortion": sums.S5 / (2.0 * nu),
        "longitudinal_color": -sums.CL / nuu,
        "lateral_color": sums.CT / nu,
    }
    out["fractional_distortion"] = (out["distortion"] / h_img) if h_img else 0.0
    return out
