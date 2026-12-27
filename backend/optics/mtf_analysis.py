"""
Diffraction MTF by two independent methods, through focus and across field.

- **FFT** (:func:`optics.pupil.otf`): the autocorrelation of the pupil
  function sampled on a square grid, by FFT.
- **Hopkins direct integration** (:func:`hopkins_otf`): for each frequency,
  the overlap integral of the pupil function with its shifted copy,
  OTF(s) = (1/A) integral P(p + s/2) P*(p - s/2) dp, evaluated by
  Gauss-Legendre quadrature over the exact overlap region (no grid, no
  aliasing). H. H. Hopkins, Proc. Phys. Soc. B 70, 449 (1957). The
  wavefront is a polynomial fitted to a few hundred traced rays and checked
  against others; where rays are blocked or the fit is poor it is traced at
  the quadrature points themselves, which is much slower.

"auto", the default, integrates the fitted wavefront, and uses the FFT
where that is not possible.

Pupil coordinates are the normalised stop coordinates of
:func:`optics.pupil.wavefront_grid`; on axis a shift of 2 (the pupil
diameter) corresponds to the cutoff frequency 2 NA' / lambda, off axis to
that times the pupil's scale (:func:`optics.pupil.pupil_matrix`). The cutoff
reported is the on-axis one. Polychromatic OTFs are
the weighted sums of the complex OTFs of each wavelength, each normalised
to 1 at zero frequency and shifted by where its chief ray lands (lateral
colour). Frequencies are in cycles/mm at the interface.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from functools import lru_cache, partial
from typing import Callable, Iterator, Optional, Sequence, Union

import numpy as np
from numpy.polynomial.chebyshev import chebvander
from scipy.linalg import solve_triangular

from . import pupil as pp
from . import raytrace as rt
from .fields import gaussian_pupil, resolve_fields, wavelength_weights
from .models import OpticalSystem

#: Frequencies or other values: a list or a NumPy array.
Values = Union[Sequence[float], np.ndarray]


def diffraction_limited_mtf(normalized_frequency) -> np.ndarray:
    """MTF of an aberration-free circular pupil at nu / nu_cutoff:
    (2/pi) (acos x - x sqrt(1 - x^2)), zero beyond the cutoff."""
    x = np.clip(np.asarray(normalized_frequency, dtype=float), 0.0, 1.0)
    return (2.0 / math.pi) * (np.arccos(x) - x * np.sqrt(1.0 - x * x))


#: Pupil points traced per call (bounds the memory of a large batch).
_CHUNK = 100_000


@lru_cache(maxsize=64)
def _gauss_nodes(n: int) -> tuple:
    x, w = np.polynomial.legendre.leggauss(n)
    return tuple(x), tuple(w)


def _gauss_rule(n: int):
    """Gauss-Legendre nodes and weights on [-1, 1]."""
    x, w = _gauss_nodes(n)
    return np.array(x), np.array(w)


def _runs(ok_row) -> list:
    """(first, last) index of each run of True in a boolean row."""
    runs = []
    j, n = 0, len(ok_row)
    while j < n:
        if not ok_row[j]:
            j += 1
            continue
        k = j
        while k + 1 < n and ok_row[k + 1]:
            k += 1
        runs.append((j, k))
        j = k + 1
    return runs


def _half_overlaps(shifts: np.ndarray, nodes: int) -> tuple:
    """
    Quadrature in u over the overlaps |u| <= h = 1 - shifts[k] of two unit
    pupils sheared by +-shifts[k]: nodes (K, 2 (nodes // 2)) and weights.

    The integrand has a kink at u = 0 and square-root ends at |u| = h, which
    hold a plain Gauss rule to a power law. So each half has its own rule,
    in tau with u = h (1 - tau^2), which makes both smooth.
    """
    h = 1.0 - shifts[:, None]
    x, w = _gauss_rule(max(nodes // 2, 1))
    tau = 0.5 * (x + 1.0)
    u = h * (1.0 - tau * tau)
    wu = h * tau * w  # du = 2 h tau dtau, dtau = w / 2
    return np.concatenate([-u, u], axis=1), np.concatenate([wu, wu], axis=1)


def _overlap_integrals(pair, shifts, nodes: int, bisections: int = 16) -> np.ndarray:
    """
    Integrals of a conj(b) over the overlaps of two unit pupils sheared by
    +-shifts[k] along u (|u| <= 1 - shifts[k]), for every k at once, by
    Gauss quadrature across (v) Gauss lines in u. ``pair(u, v, k)`` gives
    the pupil values a and b at the sheared points (0 where a ray is blocked
    or misses).

    When every quadrature point of an overlap passes, its integral is the
    plain product rule. When some are blocked (an obscuration, a shaped
    aperture, vignetting by any surface) the integrand has edges inside the
    domain, which Gauss quadrature integrates poorly. Each line is then
    split at its edges (found by probing and bisection) so every unblocked
    piece gets its own Gauss interval, and the u range is split into panels
    where the number of pieces changes (a line grazing an edge), so each
    panel's line integrals vary smoothly. Every stage traces all overlaps
    together.
    """
    shifts = np.asarray(shifts, dtype=float)
    x, w = _gauss_rule(nodes)
    K, nq = len(shifts), nodes
    halves = 1.0 - shifts
    out = np.zeros(K, dtype=complex)
    if K == 0:
        return out

    def h_of(u, k):
        return np.sqrt(np.clip(1.0 - (np.abs(u) + shifts[k]) ** 2, 0.0, None))

    def passes(a, b):
        return (np.abs(a) > 0) & (np.abs(b) > 0)

    # product rule for every overlap
    u, wu = _half_overlaps(shifts, nq)
    ks = np.repeat(np.arange(K), u.shape[1] * nq)
    H = h_of(u, np.arange(K)[:, None])
    U = np.repeat(u[:, :, None], nq, axis=2)
    V = H[:, :, None] * x[None, None, :]
    a, b = pair(U.ravel(), V.ravel(), ks)
    weight = (wu[:, :, None] * H[:, :, None] * w[None, None, :]).reshape(K, -1)
    prod = (a * np.conj(b)).reshape(K, -1)
    clean = passes(a, b).reshape(K, -1).all(axis=1)
    out[clean] = np.sum(weight * prod, axis=1)[clean]
    blocked = np.flatnonzero(~clean)
    if blocked.size == 0:
        return out

    # coarse probes: bisection then locates each edge to ~1e-5 of the pupil
    t = np.linspace(-1.0, 1.0, 2 * max(8, nq // 6) + 1)
    M = len(t)

    def probe(us, kk):
        """Pass/block of the probe points of each line (u, overlap)."""
        Vp = h_of(us, kk)[:, None] * t[None, :]
        a, b = pair(np.repeat(us, M), Vp.ravel(), np.repeat(kk, M))
        return passes(a, b).reshape(len(us), M)

    # panels in u: split where the number of unblocked pieces changes
    ub = halves[blocked, None] * x
    kb = np.repeat(blocked, nq)
    counts = np.array([len(_runs(r)) for r in probe(ub.ravel(), kb)]).reshape(
        len(blocked), nq
    )
    brk_k, brk_lo, brk_hi, brk_c = [], [], [], []
    for row, k in enumerate(blocked):
        for i in range(nq - 1):
            if counts[row, i] != counts[row, i + 1]:
                brk_k.append(k)
                brk_lo.append(ub[row, i])
                brk_hi.append(ub[row, i + 1])
                brk_c.append(counts[row, i])
    panel_edges = {int(k): [-halves[k], halves[k]] for k in blocked}
    if brk_k:
        bk = np.array(brk_k)
        lo, hi, c0 = np.array(brk_lo), np.array(brk_hi), np.array(brk_c)
        for _ in range(bisections):
            mid = 0.5 * (lo + hi)
            same = np.array([len(_runs(r)) for r in probe(mid, bk)]) == c0
            lo = np.where(same, mid, lo)
            hi = np.where(same, hi, mid)
        for k, edge in zip(bk, 0.5 * (lo + hi)):
            panel_edges[int(k)].append(float(edge))
    # Gauss lines in each panel, in proportion to its width
    line_u, line_w, line_k = [], [], []
    for kp, edges in panel_edges.items():
        e_ = sorted(edges)
        total = e_[-1] - e_[0]
        for lo_, hi_ in zip(e_[:-1], e_[1:]):
            xp, wp = _gauss_rule(max(8, math.ceil(nq * (hi_ - lo_) / total)))
            line_u.append(0.5 * (lo_ + hi_) + 0.5 * (hi_ - lo_) * xp)
            line_w.append(0.5 * (hi_ - lo_) * wp)
            line_k.append(np.full(len(xp), kp))
    LU = np.concatenate(line_u)
    LW = np.concatenate(line_w)
    LK = np.concatenate(line_k)
    LH = h_of(LU, LK)

    # pieces of each line, their edges found by bisection
    seg_line: list[int] = []
    v_lo: list[float] = []
    v_hi: list[float] = []
    todo: list[tuple] = []
    for i, row in enumerate(probe(LU, LK)):
        for j, k_ in _runs(row):
            s_ = len(seg_line)
            seg_line.append(i)
            v_lo.append(LH[i] * t[j])
            v_hi.append(LH[i] * t[k_])
            if j > 0:
                todo.append((s_, 0, LH[i] * t[j], LH[i] * t[j - 1]))
            if k_ < M - 1:
                todo.append((s_, 1, LH[i] * t[k_], LH[i] * t[k_ + 1]))
    if not seg_line:
        return out
    seg_line_a = np.array(seg_line)
    v_lo_a, v_hi_a = np.array(v_lo), np.array(v_hi)
    if todo:
        seg = np.array([e_[0] for e_ in todo])
        side = np.array([e_[1] for e_ in todo])
        good = np.array([e_[2] for e_ in todo], dtype=float)
        bad = np.array([e_[3] for e_ in todo], dtype=float)
        ue, ke = LU[seg_line_a[seg]], LK[seg_line_a[seg]]
        for _ in range(bisections):
            mid = 0.5 * (good + bad)
            ok = passes(*pair(ue, mid, ke))
            good = np.where(ok, mid, good)
            bad = np.where(ok, bad, mid)
        edge = 0.5 * (good + bad)
        v_lo_a[seg[side == 0]] = edge[side == 0]
        v_hi_a[seg[side == 1]] = edge[side == 1]
    # Gauss points along each piece, in proportion to its share of the line
    mid, rad = 0.5 * (v_lo_a + v_hi_a), 0.5 * (v_hi_a - v_lo_a)
    share = rad / np.maximum(LH[seg_line_a], 1e-300)
    n_pts = np.maximum(8, np.ceil(nq * share)).astype(int)
    Ug, Vg, Wt, Kg = [], [], [], []
    for n in np.unique(n_pts):
        sel = n_pts == n
        xp, wp = _gauss_rule(int(n))
        Vg.append((mid[sel, None] + rad[sel, None] * xp[None, :]).ravel())
        Wt.append((LW[seg_line_a[sel]][:, None] * rad[sel, None] * wp[None, :]).ravel())
        Ug.append(np.repeat(LU[seg_line_a[sel]], n))
        Kg.append(np.repeat(LK[seg_line_a[sel]], n))
    Ug_a, Vg_a, Wt_a, Kg_a = (np.concatenate(z) for z in (Ug, Vg, Wt, Kg))
    a, b = pair(Ug_a, Vg_a, Kg_a)
    sums = np.zeros(K, dtype=complex)
    np.add.at(sums, Kg_a, Wt_a * a * np.conj(b))
    out[blocked] = sums[blocked]
    return out


#: Nodes per axis when none are asked for: 48 for a perfect wavefront and 10
#: more per wave of its peak-to-valley, which resolves the integrand to
#: round-off (measured on the corpus) up to the largest number. Where rays
#: are blocked the edges limit the accuracy, and each node costs a trace.
_NODES = (48, 256)
_NODES_BLOCKED = (48, 96)


def _automatic_nodes(pv_waves: float, limits: tuple = _NODES) -> int:
    n = min(max(limits[0] + 10.0 * pv_waves, limits[0]), limits[1])
    return 2 * math.ceil(n / 2.0)


def _resolved(nodes: int, pv_waves: float) -> bool:
    """Whether ``nodes`` per axis integrate a wavefront of this
    peak-to-valley to 1e-4 or better; beyond about 21 waves no number of
    nodes in use here does."""
    return pv_waves <= (_NODES[1] - _NODES[0]) / 10.0 and nodes >= 8.0 * pv_waves


#: Orders tried when fitting the wavefront.
_FIT_ORDERS = (12, 20, 30)
#: Largest misfit (waves) at the check points: good enough to stop raising
#: the order, and acceptable at all. The misfit bounds the error in the MTF
#: on every corpus lens.
_MISFIT_GOOD = 1e-7
_MISFIT_ACCEPTED = 1e-3
#: Array elements per batch of frequencies integrated together.
_FIT_CHUNK = 2_000_000


def _basis(u, v, order: int) -> np.ndarray:
    """Chebyshev products T_i(u) T_j(v), i + j <= order, one per column."""
    i, j = _fit_terms(order)
    return chebvander(u, order)[:, i] * chebvander(v, order)[:, j]


@lru_cache(maxsize=8)
def _fit_terms(order: int) -> tuple:
    return np.nonzero(np.add.outer(range(order + 1), range(order + 1)) <= order)


#: Rows, terms and columns of the blocks of :func:`_product`: OpenBLAS shares
#: a matrix product among its threads from twice as many multiplications on.
_ROWS, _TERMS, _COLUMNS = 64, 128, 32


def _product(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    a @ b by blocks so small that the linear algebra library works them out on
    the thread that asks for them. Shared among its own threads the sums are
    rounded otherwise on another number of them, by 1e-7 in single precision,
    and several threads that each ask for shared products wait for one
    another and take several times as long.
    """
    n = b.shape[1]
    whole = n - n % _COLUMNS

    def blocks(x: np.ndarray) -> np.ndarray:  # a view (block, row, column)
        return x[:, :whole].reshape(len(x), -1, _COLUMNS).transpose(1, 0, 2)

    out = np.zeros((len(a), n), np.result_type(a, b))
    for i in range(0, len(a), _ROWS):
        into = out[i : i + _ROWS]
        sums = np.empty_like(into)
        for k in range(0, len(b), _TERMS):
            some, by = a[i : i + _ROWS, k : k + _TERMS], b[k : k + _TERMS]
            if whole:
                np.matmul(some, blocks(by), out=blocks(sums))
            np.matmul(some, by[:, whole:], out=sums[:, whole:])
            into += sums
    return out


def _factorize(columns: np.ndarray) -> tuple:
    """
    Q (transposed) and R of the columns, by Gram-Schmidt done twice, which is
    orthogonal to round-off. LAPACK's QR gives other last digits on another
    number of threads, which the fits would pass on: with this and the sums
    of :func:`_fit_coefficients` a wavefront fit is the same bit for bit in
    every process. (On some processors its threads also cost seconds here.)
    """
    n = columns.shape[1]
    Q, R = np.array(columns.T, order="C"), np.zeros((n, n))
    for j in range(n):
        for _ in range(2):
            if j:
                along = np.einsum("ij,j->i", Q[:j], Q[j])
                Q[j] -= np.einsum("i,ij->j", along, Q[:j])
                R[:j, j] += along
        R[j, j] = math.sqrt(np.einsum("i,i->", Q[j], Q[j]))
        Q[j] /= R[j, j]
    return Q, R


@lru_cache(maxsize=8)
def _fit_design(order: int) -> tuple:
    """Rings of points in the unit circle, dense at its rim, and the QR
    factors of :func:`_basis` there, for :func:`_fit_coefficients`."""
    rings, arms = order // 2 + 4, 2 * order + 3
    r = np.sin(np.pi / 2 * (np.arange(rings) + 1) / rings)
    t = np.arange(arms) * 2 * np.pi / arms
    u = np.r_[0.0, np.outer(r, np.cos(t)).ravel()]
    v = np.r_[0.0, np.outer(r, np.sin(t)).ravel()]
    return u, v, *_factorize(_basis(u, v, order))


def _fit_coefficients(order: int, values: np.ndarray) -> np.ndarray:
    """Least-squares coefficients of :func:`_basis` for values at the points
    of :func:`_fit_design`. The products are far from orthogonal over a
    circle (condition number 1e11 at order 30), so the coefficients are
    poorly determined, but with the triangular solve their errors cancel in
    the polynomial; multiplying by a pseudo-inverse loses seven digits."""
    _, _, Q, R = _fit_design(order)
    return solve_triangular(R, np.einsum("ij,j->i", Q, values))


@lru_cache(maxsize=1)
def _check_points() -> tuple:
    """Points where a fit is compared with traced rays: 80 spread over the
    unit circle and 64 on its rim, where a fit is worst."""
    rng = np.random.default_rng(1)
    r = np.r_[np.sqrt(rng.random(80)), np.ones(64)]
    t = 2 * np.pi * np.r_[rng.random(80), (np.arange(64) + 0.5) / 64]
    return r * np.cos(t), r * np.sin(t)


@dataclass
class _Fit:
    """Wavefront (waves) as a polynomial over the unit-circle pupil."""

    order: int
    coefficients: np.ndarray  # of _basis
    misfit: float  # largest difference from a traced ray, waves
    pv: float  # peak to valley, waves

    def along(self, e: np.ndarray) -> np.ndarray:
        """Coefficients C[i, j] of T_i(u) T_j(v) with u along the unit vector
        ``e`` and v across it. The rotated polynomial has the same order, so
        fitting its values is exact."""
        u, v, _, _ = _fit_design(self.order)
        rotated = _basis(u * e[0] + v * e[1], u * e[1] - v * e[0], self.order)
        C = np.zeros((self.order + 1, self.order + 1))
        C[_fit_terms(self.order)] = _fit_coefficients(
            self.order, np.einsum("ij,j->i", rotated, self.coefficients)
        )
        return C


def _fit_wavefront(waves) -> Optional[_Fit]:
    """The wavefront fitted to traced rays, or None if any of them is blocked
    or no order fits well."""
    a, b = _check_points()
    truth, ok = waves(a, b)
    if not ok.all():
        return None
    best: Optional[_Fit] = None
    for order in _FIT_ORDERS:
        u, v, _, _ = _fit_design(order)
        W, ok = waves(u, v)
        if not ok.all():
            return None
        c = _fit_coefficients(order, W)
        misfit = float(np.abs(_basis(a, b, order) @ c - truth).max())
        if best is None or misfit < best.misfit:
            best = _Fit(order, c, misfit, float(np.ptp(np.r_[W, truth])))
        if misfit < _MISFIT_GOOD:
            break
    return best if best is not None and best.misfit < _MISFIT_ACCEPTED else None


def _overlap_phases(C: np.ndarray, shifts: np.ndarray, nodes: int) -> tuple:
    """
    The wavefront sum C[i, j] T_i(u) T_j(v) at a point less that at its
    sheared twin, at the quadrature points of the overlaps of two unit
    pupils: (differences by shift, u, v and the sign of u; half-widths and
    weights by shift and u; weights by v).

    Only W(u + s, v) - W(u - s, v) enters, and both points share v, so the
    sum over i is done once per line of constant u. Lines at u and -u have
    the same half-width and share the T_j(v) too.
    """
    order = C.shape[0] - 1
    x, w = _gauss_rule(nodes)
    s = shifts[:, None]
    u, wu = _half_overlaps(shifts, nodes)
    half = u.shape[1] // 2
    H = np.sqrt(np.clip(1.0 - (np.abs(u[:, half:]) + s) ** 2, 0.0, None))
    line = (chebvander(u + s, order) - chebvander(u - s, order)) @ C
    both = np.stack([line[:, half:], line[:, :half]], axis=-1)
    dW = chebvander(H[:, :, None] * x, order) @ both
    return dW, H, wu[:, half:], w


def _fitted_overlaps(C: np.ndarray, shifts: np.ndarray, nodes: int) -> np.ndarray:
    """:func:`_overlap_integrals` for the wavefront sum C[i, j] T_i(u) T_j(v)."""
    out = np.zeros(len(shifts), dtype=complex)
    batch = max(1, _FIT_CHUNK // ((nodes // 2) * nodes * C.shape[0]))
    for start in range(0, len(shifts), batch):
        dW, H, wu, w = _overlap_phases(C, shifts[start : start + batch], nodes)
        phase = np.exp(2j * np.pi * dW).sum(axis=-1)
        out[start : start + batch] = ((phase @ w) * H * wu).sum(axis=1)
    return out


class _Pupil:
    """The pupil of one field and wavelength, vignetting factors included, as
    a unit circle: the rays' wavefront and what a frequency shifts it by."""

    def __init__(self, system, wavelength, field_x, field_y, vignetting, clip=True):
        if wavelength is None:
            wavelength = system.analysis_settings.wavelength
        seq = rt.build_sequence(system, wavelength)
        fo = rt.first_order(system, seq=seq)
        na = pp.image_space_na(system, wavelength, seq=seq, fo=fo)
        if not na > 0:
            raise ValueError("Image space is afocal: the MTF in cycles/mm is undefined")
        self.cutoff = 2.0 * na / wavelength
        self._map = pp.pupil_matrix(system, field_x, field_y, seq, fo, na, vignetting)
        self._ellipse = pp.vignetted_pupil(vignetting)
        chief = rt.chief_reference(system, field_x, field_y, seq, fo)
        #: where the chief ray lands on the image surface (x, y)
        self.landing = ((chief[0] - seq.image_origin) @ seq.image_rotation)[:2]
        self._trace = partial(
            rt.opd,
            system,
            field_x,
            field_y,
            wavelength=wavelength,
            seq=seq,
            fo=fo,
            chief=chief,
            clip=clip,
        )
        self._wavelength = wavelength

    def waves(self, u, v) -> tuple:
        """(W in waves, passed) at points of the unit circle."""
        cx, cy, ax, ay = self._ellipse
        W, ok, _ = self._trace(cx + ax * u, cy + ay * v)
        return W / self._wavelength, ok

    def values(self, u, v) -> np.ndarray:
        """exp(i k W) at points of the unit circle, 0 for failed rays."""
        out = np.zeros(u.shape, dtype=complex)
        for start in range(0, u.size, _CHUNK):
            part = slice(start, start + _CHUNK)
            W, ok = self.waves(u[part], v[part])
            out[part] = np.where(ok, np.exp(2j * math.pi * np.nan_to_num(W)), 0)
        return out

    def shift(self, angle: float) -> tuple:
        """Direction and length of the shift between the two copies of the
        pupil per unit of frequency / cutoff, for lines across ``angle``."""
        g = pp.frequency_shift(self._map, angle) / np.array(self._ellipse[2:])
        scale = float(np.hypot(*g))
        return g / scale, 2.0 * scale


def hopkins_otf(
    system: OpticalSystem,
    frequencies: Values,
    wavelength: Optional[float] = None,
    field_x: float = 0.0,
    field_y: float = 0.0,
    azimuth: float = 0.0,
    vignetting: Optional[tuple] = None,
    quadrature: Optional[int] = None,
    clip: bool = True,
    trace: bool = False,
) -> dict:
    """
    Monochromatic OTF by direct integration, tangential (along +y rotated
    by ``azimuth`` toward +x) and sagittal (across it), at ``frequencies``
    (cycles/m). ``quadrature`` is the number of nodes per axis, by default
    chosen from the wavefront. ``clip`` False lets rays pass every clear
    aperture except the stop's. ``trace`` True traces the wavefront at every
    quadrature point even where a fit would do.

    Returns the complex OTFs, the on-axis cutoff (cycles/m), the number of
    nodes used, whether they resolve the wavefront, and whether that was
    "fitted" (with its largest misfit in waves) or "traced".
    """
    pupil = _Pupil(system, wavelength, field_x, field_y, vignetting, clip)
    fit = None if trace else _fit_wavefront(pupil.waves)
    return _integrated_otf(pupil, fit, frequencies, azimuth, quadrature)


def _integrated_otf(
    pupil: _Pupil,
    fit: Optional[_Fit],
    frequencies: Values,
    azimuth: float,
    quadrature: Optional[int],
) -> dict:
    """:func:`hopkins_otf` from the fitted wavefront, or tracing without one."""
    limits = _NODES
    if fit is not None:
        pv = fit.pv
    else:
        gx, gy, _ = gaussian_pupil(10)
        W, ok = pupil.waves(gx, gy)
        if not ok.any():
            raise ValueError("No rays reach the image for this field")
        pv = float(np.ptp(W[ok]))
        if not ok.all():
            limits = _NODES_BLOCKED
    nodes = _automatic_nodes(pv, limits) if quadrature is None else int(quadrature)
    nu = np.asarray(frequencies, dtype=float)

    def otf_along(angle: float) -> np.ndarray:
        e, per_cutoff = pupil.shift(angle)
        ep = np.array([e[1], -e[0]])
        deltas = per_cutoff * nu / pupil.cutoff
        inside = deltas < 2.0
        shifts = np.concatenate([[0.0], deltas[inside] / 2.0])

        def pair(uu, vv, kk):
            """Pupil values at the two points sheared by +-shifts[kk]."""
            up = np.concatenate([uu + shifts[kk], uu - shifts[kk]])
            vp = np.concatenate([vv, vv])
            both = pupil.values(up * e[0] + vp * ep[0], up * e[1] + vp * ep[1])
            return both[: len(uu)], both[len(uu) :]

        if fit is not None:
            values = _fitted_overlaps(fit.along(e), shifts, nodes)
        else:
            values = _overlap_integrals(pair, shifts, nodes)
        area = values[0].real
        if area <= 0:
            raise ValueError("No rays reach the image for this field")
        otf = np.zeros(nu.shape, dtype=complex)
        otf[inside] = values[1:] / area
        return otf

    return {
        "frequency": nu,
        "tangential": otf_along(azimuth),
        "sagittal": otf_along(azimuth + math.pi / 2),
        "cutoff": pupil.cutoff,
        "quadrature": nodes,
        "resolved": _resolved(nodes, pv),
        "method": "traced" if fit is None else "fitted",
        "misfit_waves": None if fit is None else fit.misfit,
    }


def _largest_step(grid: pp.WavefrontGrid) -> float:
    """The largest change of the wavefront between neighbouring pupil
    samples, in waves; from half a wave the pupil function is aliased."""
    W = np.where(grid.mask, grid.W, np.nan) / grid.wavelength
    steps = np.concatenate([np.diff(W, axis=0).ravel(), np.diff(W, axis=1).ravel()])
    steps = steps[np.isfinite(steps)]
    return float(np.abs(steps).max()) if steps.size else 0.0


#: The finest pupil grid the automatic method goes to.
_FINEST_GRID = 512


def _fft_otf(
    system,
    frequencies,
    wavelength,
    field_x,
    field_y,
    azimuth,
    vignetting,
    grid,
    refine=False,
) -> dict:
    """OTF by FFT on a ``grid`` of pupil samples; ``refine`` raises it until
    the wavefront is sampled finely enough, if _FINEST_GRID can do that."""
    g = None
    while True:
        g = pp.wavefront_grid(
            system,
            field_y,
            grid,
            wavelength,
            field_x=field_x,
            vignetting=vignetting,
            coarser=g,
        )
        step = _largest_step(g)
        # the step shrinks as the grid grows: go at once to where it is 0.4
        finer = math.ceil(grid * step / 0.4)
        if step < 0.5 or not refine or finer > _FINEST_GRID:
            break
        grid = finer
    f = np.asarray(frequencies, dtype=float)
    tangential, sagittal = pp.otf(g, f, azimuth)
    return {
        "frequency": f,
        "tangential": tangential,
        "sagittal": sagittal,
        "cutoff": 2.0 * g.na_image / g.wavelength,
        "resolved": step < 0.5,
    }


def _automatic_otf(
    system, frequencies, wavelength, field_x, field_y, azimuth, vignetting, quadrature
) -> Optional[dict]:
    """Hopkins OTF of the fitted wavefront, or None where it cannot be."""
    pupil = _Pupil(system, wavelength, field_x, field_y, vignetting)
    fit = _fit_wavefront(pupil.waves)
    if fit is None:
        return None
    return _integrated_otf(pupil, fit, frequencies, azimuth, quadrature)


def _lateral_colour(system: OpticalSystem, field_x, field_y) -> list:
    """Where each wavelength's chief ray lands on the image surface, (x, y)
    from the reference wavelength's."""
    reference = system.analysis_settings.wavelength
    if all(wl == reference for wl in system.wavelengths):
        return [np.zeros(2) for _ in system.wavelengths]

    def landing(wavelength) -> np.ndarray:
        seq = rt.build_sequence(system, wavelength)
        fo = rt.first_order(system, seq=seq)
        point, _, _ = rt.chief_reference(system, field_x, field_y, seq, fo)
        return ((point - seq.image_origin) @ seq.image_rotation)[:2]

    origin = landing(reference)
    return [landing(wl) - origin for wl in system.wavelengths]


def polychromatic_otf(
    system: OpticalSystem,
    frequencies: Values,
    field_x: float = 0.0,
    field_y: float = 0.0,
    azimuth: float = 0.0,
    vignetting: Optional[tuple] = None,
    method: str = "auto",
    grid: int = 64,
    quadrature: Optional[int] = None,
) -> dict:
    """
    Weighted polychromatic OTF (frequencies in cycles/m), plus the
    polychromatic diffraction limit of the unvignetted pupil and whether the
    wavefront was sampled finely enough at every wavelength.

    ``method`` is "hopkins", "fft" (on a ``grid`` of pupil samples) or
    "auto": Hopkins, unless a surface blocks rays or the wavefront cannot be
    fitted at some wavelength, then the FFT for all of them, on a finer grid
    where ``grid`` is too coarse for the wavefront. The result's "method" is
    the one used.

    Each wavelength's OTF is taken about its own chief ray. In the sum it is
    turned by exp(2 pi i nu . d), d its chief ray's image point from the
    reference wavelength's, so the phase is about the latter and lateral
    colour lowers the MTF.
    """
    if method not in ("auto", "fft", "hopkins"):
        raise ValueError("method must be 'auto', 'fft' or 'hopkins'")
    f = np.asarray(frequencies, dtype=float)
    field = (field_x, field_y, azimuth, vignetting)
    wavelengths = system.wavelengths
    results: list = []
    refine = method == "auto"
    if method == "auto":
        for wl in wavelengths:
            r = _automatic_otf(system, f, wl, *field, quadrature)
            if r is None:
                break
            results.append(r)
        method = "hopkins" if len(results) == len(wavelengths) else "fft"
    if method == "fft":
        results = [_fft_otf(system, f, wl, *field, grid, refine) for wl in wavelengths]
    elif not results:
        results = [hopkins_otf(system, f, wl, *field, quadrature) for wl in wavelengths]
    tan = np.zeros(f.size, dtype=complex)
    sag = np.zeros(f.size, dtype=complex)
    limit = np.zeros(f.size)
    shifts = _lateral_colour(system, field_x, field_y)
    along = (math.sin(azimuth), math.cos(azimuth))
    across = (along[1], -along[0])
    for r, wt, d in zip(results, wavelength_weights(system), shifts):
        tan += wt * np.exp(2j * math.pi * f * (d @ along)) * r["tangential"]
        sag += wt * np.exp(2j * math.pi * f * (d @ across)) * r["sagittal"]
        limit += wt * diffraction_limited_mtf(f / r["cutoff"])
    return {
        "frequency": f,
        "tangential": tan,
        "sagittal": sag,
        "diffraction_limit": limit,
        "cutoff": max(r["cutoff"] for r in results),
        "resolved": all(r["resolved"] for r in results),
        "method": method,
    }


#: Largest misfit (waves) of the wavefront fits an :class:`OverlapSampling`
#: uses: about 1e-4 in the MTF.
_MISFIT_SAMPLED = 1e-5


class PupilBlocked(ValueError):
    """Rays of the pupil fail where a method needs all of them."""


@dataclass(frozen=True)
class OverlapSampling:
    """
    The polychromatic MTF of one field at one frequency as a function of a
    fixed number of quantities that follow a small change of the lens
    smoothly, where the MTF itself does not, for many states of nearly the
    same lens.

    The OTF is a sum over quadrature points j of the overlaps of the sheared
    pupils, of weight_j exp(2 pi i phase_j): phase_j, in waves, is the
    difference of the wavefront between two pupil points, lateral colour
    included. The quantities are the parts of the wavefront polynomial, which
    is orthonormal at the points it is fitted at, the lateral colour, and the
    shift of the pupils. The points, the weights and the phases of each state
    are those of its own shift: a lens that gets faster shifts its pupils
    less.
    """

    frequency: float  # cycles/m
    orders: tuple  # of the fit to each wavelength's wavefront
    nodes: int  # quadrature points per axis
    orientations: tuple  # 0 tangential, 1 sagittal
    #: about which shifts the phases are expanded, by orientation and wavelength
    shifts: np.ndarray

    @classmethod
    def of(
        cls,
        system: OpticalSystem,
        f,
        frequency: float,
        pv_waves: float = 0.0,
        orientations: tuple = (0, 1),
    ) -> "OverlapSampling":
        """The sampling for this lens and field, and wavefronts of up to
        ``pv_waves`` peak to valley (or its own, if that is larger): good to
        1e-4 where a fit of the highest order is and the wavefront differs by
        up to 15 waves across the shift of the pupil. Raises PupilBlocked
        where a ray fails."""
        orders, own = [], 0.0
        for wl in system.wavelengths:
            pupil = _Pupil(system, wl, f.hx, f.hy, f.vignetting)
            a, b = _check_points()
            truth, ok = pupil.waves(a, b)
            for order in _FIT_ORDERS:
                u, v, _, _ = _fit_design(order)
                W, passed = pupil.waves(u, v)
                if not (ok.all() and passed.all()):
                    raise PupilBlocked(f"Rays of field {f.index + 1} fail")
                c = _fit_coefficients(order, W)
                if np.abs(_basis(a, b, order) @ c - truth).max() < _MISFIT_SAMPLED:
                    break
            orders.append(order)
            own = max(own, float(np.ptp(W)))

        def plan(nodes: float) -> "OverlapSampling":
            even = 2 * math.ceil(min(nodes, 96.0) / 2.0)
            around = np.ones((len(orientations), len(orders)))
            return cls(frequency, tuple(orders), even, orientations, around)

        # What the points must resolve is the difference across the shift of
        # the pupil, a fraction of the wavefront at a low frequency.
        first = plan(24)
        row = first.sample(system, f)
        first = replace(first, shifts=first._parts(row[None])[2][0])
        largest = max(pv_waves, own)
        across = max(
            float(np.ptp(phases)) for *_, phases in first._phases(row[None])
        ) * (largest / own if own else 1.0)
        # as many points as the fit has orders: it needed them for its rim
        chosen = plan(max(12, *orders) + min(8.0 * largest, 5.0 * across))
        return replace(chosen, shifts=first.shifts)

    def sample(self, system: OpticalSystem, f) -> np.ndarray:
        """The quantities for a lens's field ``f`` (a resolved field of
        ``system``), as one row of numbers."""
        shape = (len(self.orientations), len(self.orders))
        waves: list[list] = [[] for _ in self.orientations]
        colour, moved = np.zeros(shape), np.zeros(shape)
        landing = None
        for j, (wl, order) in enumerate(zip(system.wavelengths, self.orders)):
            pupil = _Pupil(system, wl, f.hx, f.hy, f.vignetting)
            if landing is None:  # lateral colour is from the first wavelength
                landing = pupil.landing
            angles = [f.azimuth + k * math.pi / 2 for k in self.orientations]
            shifts = [pupil.shift(angle) for angle in angles]
            # traced with u along the first shift, so that one needs no turning
            e = shifts[0][0]
            u, v, Q, _ = _fit_design(order)
            W, ok = pupil.waves(u * e[0] + v * e[1], u * e[1] - v * e[0])
            if not ok.all():
                raise PupilBlocked(f"Rays of field {f.index + 1} fail")
            for k, (angle, (direction, per_cutoff)) in enumerate(zip(angles, shifts)):
                moved[k, j] = per_cutoff * self.frequency / pupil.cutoff / 2.0
                turned = W
                if k:
                    a, b = direction @ e, direction @ np.array([e[1], -e[0]])
                    basis = _basis(u * a + v * b, u * b - v * a, order)
                    turned = np.einsum("ij,j->i", basis, _fit_coefficients(order, W))
                waves[k].append(np.einsum("ij,j->i", Q, turned))
                along = np.array([math.sin(angle), math.cos(angle)])
                colour[k, j] = self.frequency * float((pupil.landing - landing) @ along)
        parts = [part for of in waves for part in of]
        return np.concatenate([*parts, colour.ravel(), moved.ravel()])

    def changes(
        self,
        system: OpticalSystem,
        f,
        polynomials: Callable[[np.ndarray, np.ndarray], np.ndarray],
        waves: np.ndarray,
        landings: np.ndarray,
    ) -> np.ndarray:
        """
        What small changes of the wavefront add to the numbers :meth:`sample`
        gives of the field ``f`` of ``system``, one row each. ``waves``
        (changes, wavelengths, coefficients) are sums of ``polynomials`` (px,
        py), in waves, and ``landings`` (changes, wavelengths, x and y) move
        the chief ray's image point. The shifts are taken to stay.
        """
        n = len(waves)
        cx, cy, ax, ay = pp.vignetted_pupil(f.vignetting)
        pupils = [
            _Pupil(system, wl, f.hx, f.hy, f.vignetting) for wl in system.wavelengths
        ]
        parts, colour = [], []
        for k, orientation in enumerate(self.orientations):
            angle = f.azimuth + orientation * math.pi / 2
            along = np.array([math.sin(angle), math.cos(angle)])
            for j, (pupil, order) in enumerate(zip(pupils, self.orders)):
                e, _ = pupil.shift(angle)
                u, v, Q, _ = _fit_design(order)
                # v across the shift on the same side as in sample
                side = 1.0 if k == 0 else -1.0
                x = u * e[0] + side * v * e[1]
                y = u * e[1] - side * v * e[0]
                values = polynomials(cx + ax * x, cy + ay * y)
                parts.append(waves[:, j] @ np.einsum("ij,jc->ci", Q, values))
                moved = (landings[:, j] - landings[:, 0]) @ along
                colour.append(self.frequency * moved[:, None])
        return np.concatenate([*parts, *colour, np.zeros((n, len(parts)))], axis=1)

    def _parts(self, rows: np.ndarray) -> tuple:
        """The wavefronts' parts (a block of columns for each orientation and
        wavelength), the lateral colour and the shifts (rows, orientations,
        wavelengths)."""
        shape = (len(rows), *self.shifts.shape)
        many = self.shifts.size
        sizes = [len(_fit_terms(order)[0]) for order in self.orders]
        ends = np.cumsum(sizes * len(self.orientations))
        blocks = np.split(rows[:, : ends[-1]], ends[:-1], axis=1)
        colour = rows[:, ends[-1] : ends[-1] + many].reshape(shape)
        return blocks, colour, np.clip(rows[:, -many:], 0.0, 1.0).reshape(shape)

    def _phases(self, rows: np.ndarray) -> Iterator[tuple]:
        """(orientation, wavelength, their shifts by row, phases by row, u and
        v and the sign of u) for one after the other."""
        blocks, colour, shifts = self._parts(rows)
        for (a, k), block in zip(np.ndindex(self.shifts.shape), blocks):
            mid, table, sizes = _phase_tables(
                self.orders[k], float(self.shifts[a, k]), self.nodes
            )
            s = shifts[:, a, k]
            by = s[:, None] - mid
            parts = np.concatenate([block, by * block, by * by * block], axis=1)
            # most are nothing, the more so of the higher powers
            some = np.flatnonzero(np.abs(parts).max(axis=0) * sizes > _NO_PHASE)
            # single precision is 1e-7 of a wave, at half the time
            phases = _product(parts[:, some].astype(np.float32), table[some])
            phases += colour[:, a, k, None].astype(np.float32)
            half = self.nodes // 2
            yield a, k, s, phases.reshape(len(rows), half, self.nodes, 2)

    def mtf(self, rows: np.ndarray, wavelength_weights: Sequence[float]) -> np.ndarray:
        """(n, orientations): the MTF of n rows of numbers as :meth:`sample`
        gives them."""
        otf = np.zeros((len(rows), len(self.orientations)), dtype=complex)
        half = self.nodes // 2
        w = _gauss_rule(self.nodes)[1].astype(np.float32)
        for a, k, s, phases in self._phases(rows):
            u, wu = (x[:, half:] for x in _half_overlaps(s, self.nodes))
            H = np.sqrt(np.clip(1.0 - (u + s[:, None]) ** 2, 0.0, None))
            angle = np.float32(2 * np.pi) * (phases - np.rint(phases))
            of = wavelength_weights[k] / math.pi * H * wu
            for part, unit in ((np.cos(angle), 1.0), (np.sin(angle), 1j)):
                by_line = np.einsum("nuvs,v->nu", part, w)
                otf[:, a] += unit * np.einsum("nu,nu->n", by_line, of)
        return np.abs(otf)


#: How far apart the shifts are, as a share of the shift, that give the
#: derivatives of the phases of an :class:`OverlapSampling` by it.
_APART = 0.01
#: A part of the wavefront that adds less than this to any phase is none, waves.
_NO_PHASE = 1e-6


@lru_cache(maxsize=24)
def _phase_tables(order: int, shift: float, nodes: int) -> tuple:
    """A shift (``shift``, or a little less at the cutoff), the phases there of
    the polynomials that are orthonormal at the points of :func:`_fit_design`,
    in rows, as :func:`_overlap_phases` orders them, with their first derivative
    and half the second by the shift; and the largest number in each row."""
    i, j = _fit_terms(order)
    _, _, _, R = _fit_design(order)
    # column by column: together they are shared among threads
    into = np.stack([solve_triangular(R, e) for e in np.eye(len(R))], axis=1)
    x = _gauss_rule(nodes)[0]
    step = _APART * max(shift, _APART)
    mid = min(shift, 1.0 - step)
    tables = []
    for s in (mid - step, mid, mid + step):
        u = _half_overlaps(np.array([s]), nodes)[0][0]
        half = len(u) // 2
        H = np.sqrt(np.clip(1.0 - (np.abs(u[half:]) + s) ** 2, 0.0, None))
        line = chebvander(u + s, order) - chebvander(u - s, order)
        by_u = np.stack([line[half:], line[:half]], axis=-1)[:, i]
        by_v = chebvander(H[:, None] * x, order)[:, :, j]
        table = np.einsum("uts,uvt->tuvs", by_u, by_v).reshape(len(i), -1)
        tables.append(_product(into.T, table))
    low, here, high = tables
    slope, bend = (high - low) / (2 * step), (high - 2 * here + low) / (2 * step**2)
    out = np.concatenate([here, slope, bend])
    return mid, out.astype(np.float32), np.abs(out).max(axis=1)


def _method_used(results: list) -> str:
    """One name for a scan: the FFT if any of its points needed it."""
    return "fft" if any(r["method"] == "fft" for r in results) else "hopkins"


def _field(system: OpticalSystem, index: int):
    tracing, fields = resolve_fields(system)
    if not 0 <= index < len(fields):
        raise ValueError(f"Field {index} does not exist ({len(fields)} fields)")
    return tracing, fields[index]


def mtf_curves(
    system: OpticalSystem,
    index: int = 0,
    frequencies_mm: Optional[Values] = None,
    method: str = "auto",
    grid: int = 64,
    quadrature: Optional[int] = None,
) -> dict:
    """Polychromatic MTF of one field-table entry (cycles/mm)."""
    tracing, f = _field(system, index)
    if frequencies_mm is None:
        cut = (
            max(2.0 * pp.image_space_na(tracing, wl) / wl for wl in system.wavelengths)
            / 1e3
        )
        frequencies_mm = np.linspace(0.0, cut, 41)
    fm = np.asarray(frequencies_mm, dtype=float)
    r = polychromatic_otf(
        tracing, fm * 1e3, f.hx, f.hy, f.azimuth, f.vignetting, method, grid, quadrature
    )
    return {
        "field": index,
        "method": r["method"],
        "frequency_cyc_per_mm": fm.tolist(),
        "tangential": np.abs(r["tangential"]).tolist(),
        "sagittal": np.abs(r["sagittal"]).tolist(),
        "diffraction_limit": r["diffraction_limit"].tolist(),
        "cutoff_cyc_per_mm": r["cutoff"] / 1e3,
        "resolved": r["resolved"],
    }


def best_focus_shift(
    system: OpticalSystem,
    field_x: float = 0.0,
    field_y: float = 0.0,
    vignetting: Optional[tuple] = None,
    grid: int = 32,
    step: float = 1e-6,
) -> float:
    """
    Image-plane shift (m) minimising the RMS wavefront error at the
    analysis wavelength (piston removed): W(z) is linear in z to first order,
    so z* = -<W0 - mean, G> / <G, G> with G = dW/dz by a central difference.
    """
    lam = system.analysis_settings.wavelength

    def wave(dz):
        g = pp.wavefront_grid(
            pp.defocused(system, dz),
            field_y,
            grid,
            lam,
            field_x=field_x,
            vignetting=vignetting,
        )
        return g.W, g.mask

    W0, m0 = wave(0.0)
    Wp, mp = wave(step)
    Wm, mm = wave(-step)
    m = m0 & mp & mm
    if not m.any():
        raise ValueError("No rays reach the image for this field")
    w0 = W0[m] - W0[m].mean()
    G = (Wp[m] - Wm[m]) / (2 * step)
    G = G - G.mean()
    gg = float(G @ G)
    return -float(w0 @ G) / gg if gg > 0 else 0.0


def through_focus_mtf(
    system: OpticalSystem,
    frequency_mm: float,
    index: int = 0,
    defocus_range: Optional[tuple] = None,
    points: int = 21,
    method: str = "auto",
    grid: int = 48,
    quadrature: Optional[int] = None,
) -> dict:
    """
    Polychromatic MTF at one frequency against image-plane position, for one
    field-table entry.

    Default range: the best focus at a given frequency lies between the
    image plane (paraxial focus) and beyond the minimum-RMS-wavefront focus
    z* (:func:`best_focus_shift`); for an uncorrected lens these are far
    apart and the MTF may have several local peaks. So a coarse scan covers
    [min(0, z*), max(0, z*)] widened by max(s, |z*| / 4), s = 4 lambda N'^2
    (twice the diffraction depth of focus), and the returned scan spans +-s
    about the highest coarse point. For a corrected lens (z* ~ 0) that is
    just +-s about the image plane.

    Returns the best-focus positions (tangential, sagittal, and of their
    mean), the range over which the mean stays above half its peak, and
    whether the peak lies at an end of the scan (then it may lie beyond).
    """
    tracing, f = _field(system, index)
    if defocus_range is None:
        lam = system.analysis_settings.wavelength
        n_w = 1.0 / (2.0 * pp.image_space_na(tracing, lam))
        span = 4.0 * lam * n_w * n_w
        z_rms = best_focus_shift(tracing, f.hx, f.hy, f.vignetting)
        pad = max(span, abs(z_rms) / 4.0)
        lo, hi = min(0.0, z_rms) - pad, max(0.0, z_rms) + pad
        if hi - lo > 4.0 * span:
            coarse = np.linspace(lo, hi, 31)
            vals = []
            for d in coarse:
                r = polychromatic_otf(
                    pp.defocused(tracing, float(d)),
                    [frequency_mm * 1e3],
                    f.hx,
                    f.hy,
                    f.azimuth,
                    f.vignetting,
                    method,
                    grid,
                    quadrature,
                )
                vals.append(abs(r["tangential"][0]) + abs(r["sagittal"][0]))
            centre = float(coarse[int(np.argmax(vals))])
            span = max(span, 2.0 * (coarse[1] - coarse[0]))
        else:
            centre = 0.0
        defocus_range = (centre - span, centre + span)
        auto = True
    else:
        auto = False

    results: list = []

    def scan(rng):
        zz = np.linspace(rng[0], rng[1], int(points))
        tt, ss = [], []
        results.clear()
        for d in zz:
            r = polychromatic_otf(
                pp.defocused(tracing, float(d)),
                [frequency_mm * 1e3],
                f.hx,
                f.hy,
                f.azimuth,
                f.vignetting,
                method,
                grid,
                quadrature,
            )
            results.append(r)
            tt.append(float(abs(r["tangential"][0])))
            ss.append(float(abs(r["sagittal"][0])))
        return zz, np.array(tt), np.array(ss)

    z, tan_a, sag_a = scan(defocus_range)
    # an automatic range follows the peak if it lands on an edge
    for _ in range(3 if auto else 0):
        k = int(np.argmax(tan_a + sag_a))
        if k not in (0, len(z) - 1):
            break
        half = (z[-1] - z[0]) / 2
        shift = half if k == len(z) - 1 else -half
        z, tan_a, sag_a = scan((z[0] + shift, z[-1] + shift))
    tan, sag = tan_a.tolist(), sag_a.tolist()
    mean = 0.5 * (tan_a + sag_a)
    above = z[mean >= 0.5 * mean.max()]
    return {
        "field": index,
        "method": _method_used(results),
        "resolved": all(r["resolved"] for r in results),
        "frequency_cyc_per_mm": frequency_mm,
        "defocus_mm": (z * 1e3).tolist(),
        "tangential": tan,
        "sagittal": sag,
        "best_focus_mm": {
            "tangential": float(z[np.argmax(tan_a)] * 1e3),
            "sagittal": float(z[np.argmax(sag_a)] * 1e3),
            "mean": float(z[np.argmax(mean)] * 1e3),
        },
        "half_peak_range_mm": (
            float((above.max() - above.min()) * 1e3) if above.size >= 2 else 0.0
        ),
        "peak_at_scan_edge": bool(int(np.argmax(mean)) in (0, len(z) - 1)),
    }


def _interpolated_vignetting(fields, fraction: float) -> tuple:
    """Vignetting factors at a fraction of the largest field, linear in the
    radial field between the table entries (none without factors)."""
    rows = sorted((math.hypot(f.hx, f.hy), f.vignetting) for f in fields)
    radii = np.array([r for r, _ in rows])
    vig = np.array([v for _, v in rows], dtype=float)
    if len(rows) == 1:
        return tuple(vig[0])
    return tuple(float(np.interp(fraction, radii, vig[:, k])) for k in range(4))


def mtf_vs_field(
    system: OpticalSystem,
    frequencies_mm: Sequence[float] = (10.0, 30.0, 50.0),
    points: int = 11,
    method: str = "auto",
    grid: int = 48,
    quadrature: Optional[int] = None,
) -> dict:
    """
    Polychromatic tangential and sagittal MTF at each frequency from the
    axis to the largest field, along the direction of the largest field-table
    entry, with vignetting interpolated from the table.
    """
    tracing, fields = resolve_fields(system)
    far = max(fields, key=lambda f: math.hypot(f.hx, f.hy))
    r_far = math.hypot(far.hx, far.hy)
    dir_x, dir_y = (far.hx / r_far, far.hy / r_far) if r_far > 0 else (0.0, 1.0)
    azimuth = math.atan2(dir_x, dir_y) if r_far > 0 else 0.0
    fracs = np.linspace(0.0, 1.0, int(points)) * (r_far if r_far > 0 else 1.0)
    fm = np.asarray(frequencies_mm, dtype=float)
    tan = np.zeros((fracs.size, fm.size))
    sag = np.zeros((fracs.size, fm.size))
    results: list = []
    for i, h in enumerate(fracs):
        r = polychromatic_otf(
            tracing,
            fm * 1e3,
            h * dir_x,
            h * dir_y,
            azimuth,
            _interpolated_vignetting(fields, float(h)),
            method,
            grid,
            quadrature,
        )
        results.append(r)
        tan[i] = np.abs(r["tangential"])
        sag[i] = np.abs(r["sagittal"])
    return {
        "method": _method_used(results),
        "resolved": all(r["resolved"] for r in results),
        "field_fraction": (fracs / (r_far if r_far > 0 else 1.0)).tolist(),
        "frequencies_cyc_per_mm": fm.tolist(),
        "tangential": tan.T.tolist(),  # one row per frequency
        "sagittal": sag.T.tolist(),
    }
