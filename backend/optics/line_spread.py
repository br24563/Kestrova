"""
Line and edge spread functions of one field, polychromatic.

The line spread function (LSF) is the image of a thin line: the point spread
function summed along the line. Its Fourier transform is the OTF, whose
modulus is the MTF (:mod:`optics.mtf_analysis`), and it is computed from the
same pupil function P = exp(2 pi i W), W the wavefront in waves:

- where every ray passes, from the fitted wavefront, by Parseval's theorem:

      LSF(s) = integral dv |integral P(u, v) exp(-2 pi i u s / c) du|^2
               / (pi c),

  u the pupil coordinate along the spread and c the shear of the pupil per
  unit of frequency. This is exactly the transform of the OTF that the MTF
  takes, in a form that needs no list of frequencies and is never negative;
- where rays are blocked, or the wavefront cannot be fitted, the MTF is by
  FFT, and LSF(s) = 2 Re of the integral over 0 < nu < nu_c of
  OTF(nu) exp(-2 pi i nu s) of that OTF;
- where the aberrations are too large for either (hundreds of waves), the
  image is one of rays, and the LSF is the light of a dense set of rays in
  equal steps of s ("geometric"). Where rays pile up at a caustic their
  line is infinitely sharp; no step is finer than half an Airy radius, so
  a width of about that is a limit, not a measurement.

Lateral colour and vignetting are included as in the MTF. The LSF has the
area of all the light that reaches the image, 1. The edge spread function
(ESF), the image of the edge of a bright half-plane, is its running integral.

"Tangential" is the spread along the field direction, as for the tangential
MTF: the image of a line perpendicular to it. Positions s are measured from
the reference wavelength's chief ray, along the field direction (rotated from
+y toward +x) and, for the sagittal one, across it.

The LSF of a perfect circular pupil is 8 nu_c / (3 pi) at the centre and
(3 pi / 8) H1(2 v) / v^2 of that at v = 2 pi NA' s / lambda, H1 the Struve
function.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import struve

from . import pupil as pp
from . import raytrace as rt
from .diffraction import AIRY_RADIUS
from .fields import _image_local, pupil_samples, resolve_fields, wavelength_weights
from .models import OpticalSystem
from .mtf_analysis import (
    _fit_wavefront,
    _gauss_rule,
    _lateral_colour,
    _Pupil,
    polychromatic_otf,
)

#: Nodes along each axis of the pupil and frequencies of the OTF: at least
#: so many, and more for a wide image, whose integrands oscillate. Above the
#: largest number of nodes the image is some 300 fringes wide.
_NODES = 32
_MOST_NODES = 1024
_FREQUENCIES = 64
#: Rays per wavelength of a geometric line spread.
_RAYS = 240_000
#: Positions returned when no number is asked for.
_POINTS = (201, 2001)


def diffraction_limited_lsf(position, na: float, wavelength: float) -> np.ndarray:
    """LSF (1/m, unit area) of an aberration-free circular pupil."""
    v = 2.0 * math.pi * na * np.abs(np.asarray(position, dtype=float)) / wavelength
    near = v < 1e-3  # there 1 - 4 v^2 / 15
    safe = np.where(near, 1.0, v)
    shape = np.where(
        near,
        1.0 - 4.0 * v * v / 15.0,
        3.0 * math.pi / 8.0 * struve(1, 2.0 * safe) / safe**2,
    )
    return 16.0 * na / (3.0 * math.pi * wavelength) * shape


def _chief_landing(system, field, wavelength) -> np.ndarray:
    """Image point (x, y) of the field's reference ray."""
    seq = rt.build_sequence(system, wavelength)
    fo = rt.first_order(system, seq=seq)
    point, _, _ = rt.chief_reference(system, field.hx, field.hy, seq, fo)
    return ((point - seq.image_origin) @ seq.image_rotation)[:2]


def _ray_reach(system, field, along, across) -> tuple:
    """How far from the reference chief ray any ray of the field lands, along
    the field direction and across it, over all wavelengths."""
    px, py, _ = pupil_samples(10, field.vignetting)
    centre = _chief_landing(system, field, system.analysis_settings.wavelength)
    reach = np.zeros(2)
    for wl in system.wavelengths:
        b, seq, _ = rt.trace_field_rays(system, field.hx, field.hy, px, py, wl)
        if b.valid.any():
            d = _image_local(seq, b)[:, :2][b.valid] - centre
            reach = np.maximum(
                reach, [np.abs(d @ along).max(), np.abs(d @ across).max()]
            )
    return float(reach[0]), float(reach[1])


def _rule(cutoffs: list[float], count: int) -> tuple:
    """Gauss-Legendre nodes and weights over 0 to the largest cutoff, in
    pieces between the cutoffs, where the OTF has kinks."""
    edges = [0.0]
    for c in sorted(cutoffs):
        if c - edges[-1] > 1e-6 * max(cutoffs):
            edges.append(c)
    nodes, weights = [], []
    for a, b in zip(edges, edges[1:]):
        x, w = np.polynomial.legendre.leggauss(
            max(16, math.ceil(count * (b - a) / edges[-1]))
        )
        nodes.append(0.5 * (a + b) + 0.5 * (b - a) * x)
        weights.append(0.5 * (b - a) * w)
    return np.concatenate(nodes), np.concatenate(weights)


def _pupil_lines(C, half_shear: float, start: float, step: float, count: int, nodes):
    """
    LSF (1/m) at start + step * (0 ... count - 1) of a full pupil with the
    wavefront sum C[i, j] T_i(u) T_j(v) waves; ``half_shear`` is half the
    pupil's shear per unit of frequency (m).

    The chords of constant v = sin(t) have the half-length cos(t), so the
    integrand is smooth in t. The positions are split as p * Q + q: the
    exponentials factor, and each chord takes one small matrix product.
    """
    nu, nv = nodes
    order = C.shape[0] - 1
    x, wx = _gauss_rule(nu)
    t, wt = _gauss_rule(nv)
    v, half = np.sin(0.5 * math.pi * t), np.cos(0.5 * math.pi * t)
    lines = np.polynomial.chebyshev.chebvander(v, order) @ C.T  # (v, i)
    q_count = math.ceil(math.sqrt(count))
    p_count = math.ceil(count / q_count)
    coarse = start + step * q_count * np.arange(p_count)
    small = step * np.arange(q_count)
    out = np.zeros(p_count * q_count)
    # chords at v and -v have the same length, so the same exponentials
    batch = max(1, 1_000_000 // ((p_count + q_count + order) * nu))
    for k in range(0, nv // 2, batch):
        chord = np.arange(k, min(k + batch, nv // 2))
        u = half[chord, None] * x
        powers = np.polynomial.chebyshev.chebvander(u, order)
        turn = -1j * math.pi / half_shear * u[:, None, :]
        left = np.exp(turn * coarse[:, None]) * (wx * half[chord, None])[:, None]
        right = np.exp(turn * small[:, None]).transpose(0, 2, 1)
        weight = 0.5 * math.pi * wt[chord] * half[chord]
        for side in (chord, nv - 1 - chord):
            W = (powers @ lines[side][:, :, None])[:, None, :, 0]
            field = (left * np.exp(2j * math.pi * W)) @ right  # (v, p, q)
            out += weight @ (field.real**2 + field.imag**2).reshape(len(chord), -1)
    return out[:count] / (math.pi * 2.0 * half_shear)


def _landings(system, field, directions: dict) -> list:
    """For each wavelength, the light of one ray and how far from the
    reference chief ray each lands, by direction."""
    centre = _chief_landing(system, field, system.analysis_settings.wavelength)
    # equal areas along a spiral: evenly spread in every direction
    k = np.arange(_RAYS)
    r, turn = np.sqrt((k + 0.5) / _RAYS), k * math.pi * (3.0 - math.sqrt(5.0))
    cx, cy, ax, ay = pp.vignetted_pupil(field.vignetting)
    px, py = cx + ax * r * np.cos(turn), cy + ay * r * np.sin(turn)
    out = []
    for wl, w in zip(system.wavelengths, wavelength_weights(system)):
        b, seq, _ = rt.trace_field_rays(system, field.hx, field.hy, px, py, wl)
        if not b.valid.any():
            raise ValueError("No rays reach the image for this field")
        landed = _image_local(seq, b)[:, :2][b.valid] - centre
        out.append((w / b.valid.sum(), {n: landed @ d for n, d in directions.items()}))
    return out


def _ray_lines(landings: list, half: float, count: int) -> tuple:
    """Geometric LSF (1/m) at ``count`` positions from -half to half, each the
    mean over one step, and ESF, both dicts by direction."""
    step = 2.0 * half / (count - 1)
    edges = -half + step * (np.arange(count + 1) - 0.5)
    spread = {name: np.zeros(count) for name in landings[0][1]}
    edge = {name: np.zeros(count) for name in spread}
    for light, landed in landings:
        for name, at in landed.items():
            binned = light * np.histogram(at, edges)[0]
            spread[name] += binned / step
            before = light * (at < edges[0]).sum()
            edge[name] += before + np.cumsum(binned) - 0.5 * binned
    return spread, edge


def _bulk(landings: list, share: float) -> float:
    """Half-width of the view that holds ``share`` of every colour's light,
    in both directions."""
    return max(
        float(np.quantile(np.abs(at), share))
        for _, landed in landings
        for at in landed.values()
    )


def _full_width(s: np.ndarray, y: np.ndarray) -> Optional[float]:
    """Distance between the outermost points at half the maximum; None if
    the view cuts it off."""
    half = 0.5 * y.max()
    above = np.flatnonzero(y >= half)
    i, j = int(above[0]), int(above[-1])
    if i == 0 or j == len(s) - 1:
        return None
    near = slice(max(0, i - 3), i + 3), slice(max(0, j - 2), j + 4)
    left, right = (CubicSpline(s[k], y[k]).solve(half, extrapolate=False) for k in near)
    return float(right.max() - left.min())


def line_spread(
    system: OpticalSystem,
    index: int = 0,
    points: Optional[int] = None,
    half_width_mm: Optional[float] = None,
    method: str = "auto",
) -> dict:
    """
    Polychromatic line and edge spread of one field-table entry.

    The view spans ``half_width_mm`` to each side of the reference chief ray,
    by default 8 Airy radii or 1.1 times as far as any ray lands, whichever
    is more (for a "geometric" one at most 1.5 times what holds 98 % of the
    light), at ``points`` positions (default: enough to show the fringes).
    ``method`` is that of the MTF.

    Returns positions (mm), the LSF in both directions and that of the
    diffraction limit of the unvignetted pupil (1/mm, unit area), the edge
    spreads, the full widths at half maximum (None where the view cuts them),
    the peaks as fractions of the diffraction limit's, and ``resolved``:
    whether the wavefront could be sampled finely enough for diffraction. If
    not, the ``method`` is "geometric" and the spreads are those of rays.
    """
    if method not in ("auto", "fft", "hopkins"):
        raise ValueError("method must be 'auto', 'fft' or 'hopkins'")
    tracing, fields = resolve_fields(system)
    if not 0 <= index < len(fields):
        raise ValueError(f"Field {index} does not exist ({len(fields)} fields)")
    f = fields[index]
    lam = system.analysis_settings.wavelength
    along = np.array([math.sin(f.azimuth), math.cos(f.azimuth)])
    directions = {"tangential": along, "sagittal": np.array([along[1], -along[0]])}
    angles = {"tangential": f.azimuth, "sagittal": f.azimuth + math.pi / 2}
    reach = max(_ray_reach(tracing, f, *directions.values()))
    airy = AIRY_RADIUS * lam / pp.image_space_na(tracing, lam)
    image = max(8.0 * airy, 1.1 * reach)
    if half_width_mm is not None and not half_width_mm > 0:
        raise ValueError("The half width must be positive")
    half = image if half_width_mm is None else half_width_mm * 1e-3

    weights = wavelength_weights(system)
    pupils = [
        _Pupil(tracing, wl, f.hx, f.hy, f.vignetting) for wl in system.wavelengths
    ]
    # where the OTF ends, for each direction and wavelength
    cutoffs = {
        name: [2.0 * p.cutoff / p.shift(angle)[1] for p in pupils]
        for name, angle in angles.items()
    }
    cutoff = max(max(c) for c in cutoffs.values())
    # light is calculated this far out, for the share that falls outside the
    # view. Along a chord of the pupil the integrand's phase turns by
    # pi * cutoff * distance, which sets the number of nodes
    margin = 24.0 * airy
    colour = _lateral_colour(tracing, f.hx, f.hy)
    away = max(float(np.hypot(*d)) for d in colour)

    def nodes_for(view: float) -> list[int]:
        along_u = _NODES + 1.8 * (view + margin + reach + away) * cutoff
        across_u = along_u + 1.8 * reach * cutoff
        return [2 * math.ceil(n / 2.0) for n in (along_u, across_u)]

    resolved = max(nodes_for(image)) <= _MOST_NODES
    if resolved and max(nodes_for(half)) > _MOST_NODES:
        raise ValueError("The view is too wide for the diffraction calculation")
    given = points
    if points is None:
        points = min(max(_POINTS[0], math.ceil(5.0 * half * cutoff)), _POINTS[1])
    points = int(points) + 1 - int(points) % 2  # one of them on the chief ray
    s = np.linspace(-half, half, points)
    # calculated: several to a fringe
    split = max(1, math.ceil((s[1] - s[0]) * cutoff / 0.15))
    step = (s[1] - s[0]) / split
    fine = step * np.arange(-split * (points // 2), split * (points // 2) + 1)

    fits: list = []
    if method != "fft" and resolved:
        for p in pupils:
            fits.append(_fit_wavefront(p.waves))
            if fits[-1] is None:
                fits = []
                break
        if not fits and method == "hopkins":
            raise ValueError(
                "Rays of this field are blocked: use the method 'auto' or 'fft'"
            )
    spread, edge = {}, {}
    if fits:
        used = "hopkins"
        beyond = math.ceil(margin / step)
        wide = step * np.arange(-(fine.size // 2) - beyond, fine.size // 2 + beyond + 1)
        for name, angle in angles.items():
            total = np.zeros(wide.size)
            for p, fit, w, d in zip(pupils, fits, weights, colour):
                e, per_cutoff = p.shift(angle)
                total += w * _pupil_lines(
                    fit.along(e),
                    0.5 * per_cutoff / p.cutoff,
                    wide[0] - float(d @ directions[name]),
                    step,
                    wide.size,
                    nodes_for(half),
                )
            running = CubicSpline(wide, total).antiderivative()(wide)
            # what is left falls about evenly on the two sides
            running += 0.5 * (1.0 - running[-1])
            inside = slice(beyond, beyond + fine.size)
            spread[name], edge[name] = total[inside], running[inside]
    elif resolved:
        used = "fft"
        nu, weight = _rule(
            [c for row in cutoffs.values() for c in row],
            math.ceil(_FREQUENCIES + 1.6 * cutoff * (half + reach)),
        )
        r = polychromatic_otf(tracing, nu, f.hx, f.hy, f.azimuth, f.vignetting, method)
        resolved = r["resolved"]
        for name in directions if resolved else ():
            spread[name], edge[name] = np.empty(fine.size), np.empty(fine.size)
            for k in range(0, fine.size, 2048):
                part = slice(k, k + 2048)
                turned = np.exp(-2j * math.pi * np.outer(fine[part], nu)) * r[name]
                spread[name][part] = 2.0 * turned.real @ weight
                edge[name][part] = 0.5 - turned.imag @ (weight / (math.pi * nu))
    if not resolved:
        used, split = "geometric", 1
        landings = _landings(tracing, f, directions)
        if half_width_mm is None:  # a few far rays do not set the view
            half = min(half, max(8.0 * airy, 1.5 * _bulk(landings, 0.98)))
        if given is None:
            points = _POINTS[0] // 2 + 1
        # steps as fine as the line needs, each holding enough rays; finer
        # than an Airy radius there is no detail
        while True:
            count = (points - 1) * split + 1
            step = 2.0 * half / (count - 1)
            spread, edge = _ray_lines(landings, half, count)
            fine = np.linspace(-half, half, count)
            found = [_full_width(fine, y) for y in spread.values()]
            narrow = any(w is not None and w < 8.0 * step for w in found)
            if not narrow or step < airy:
                break
            if given is None and points < 2 * _POINTS[0]:
                points = 2 * points - 1
            else:
                split *= 2
        s = np.linspace(-half, half, points)

    perfect = [
        (w, 0.5 * p.cutoff * wl, wl)
        for w, p, wl in zip(weights, pupils, system.wavelengths)
    ]
    limit = np.sum(
        [w * diffraction_limited_lsf(s, na, wl) for w, na, wl in perfect], axis=0
    )
    limit_peak = float(limit[points // 2])
    widths = {name: _full_width(fine, y) for name, y in spread.items()}
    return {
        "field": index,
        "method": used,
        "position_mm": (s * 1e3).tolist(),
        "tangential": (spread["tangential"][::split] * 1e-3).tolist(),
        "sagittal": (spread["sagittal"][::split] * 1e-3).tolist(),
        "diffraction_limit": (limit * 1e-3).tolist(),
        "edge": {name: y[::split].tolist() for name, y in edge.items()},
        "fwhm_mm": {n: None if w is None else w * 1e3 for n, w in widths.items()},
        "peak_ratio": {n: float(y.max() / limit_peak) for n, y in spread.items()},
        "cutoff_cyc_per_mm": cutoff * 1e-3,
        "resolved": bool(resolved),
    }
