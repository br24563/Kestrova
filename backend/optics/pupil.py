"""
Pupil-function diffraction: wavefront maps, PSF, MTF and Strehl ratio.

The wavefront W(px, py) is the real-ray optical path difference on the
exit-pupil reference sphere (:func:`optics.raytrace.opd`). The pupil
function is P = A exp(2 pi i W / lambda) with A = 1 inside the traced
(unvignetted) pupil and 0 elsewhere. Then:

    PSF(x)  = |FFT{P}|^2              (Fraunhofer, scalar diffraction)
    OTF(nu) = autocorrelation of P, normalised to 1 at nu = 0
    Strehl  = PSF peak / peak of the aberration-free PSF of the same pupil
            = |sum P|^2 / |sum A|^2

Sampling: the normalised pupil is mapped linearly onto image-space direction
cosines, which is exact for an aplanatic pupil and is the standard
assumption of FFT diffraction codes. On axis (-1..1) maps to (-NA'..NA'),
with NA' the real marginal-ray numerical aperture. Off axis the pupil is
foreshortened, differently along and across the field, so the map is a
matrix M measured from the real edge rays of the field (pupil_matrix): a
pupil displacement dp changes the direction cosines by NA' M dp. A frequency
nu along the image direction e is then the pupil shift M^-1 e lambda nu / NA',
and output m of an N-point FFT with pupil spacing dp is the image point
M^-T m lambda / (N NA' dp).

All lengths are in meters, frequencies in cycles per meter.
"""

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.ndimage import binary_dilation

from .models import OpticalSystem, ImagePlane
from . import raytrace as rt


@dataclass
class WavefrontGrid:
    px: np.ndarray  # (n, n) normalised pupil x
    py: np.ndarray  # (n, n) normalised pupil y
    W: np.ndarray  # (n, n) OPD in meters, NaN outside / vignetted
    mask: np.ndarray  # (n, n) bool, rays that reached the image
    wavelength: float
    na_image: float  # real image-space NA (n' sin U')
    field_fraction: float
    first_order: rt.FirstOrder
    # pupil_matrix of the field; None without one (afocal image space, or a
    # field whose edge rays the lens cannot pass)
    pupil_map: Optional[np.ndarray] = None

    @property
    def values(self) -> np.ndarray:
        return self.W[self.mask]

    @property
    def peak_to_valley(self) -> float:
        v = self.values
        return float(np.ptp(v)) if v.size else 0.0


def image_space_na(
    system: OpticalSystem, wavelength: Optional[float] = None, seq=None, fo=None
) -> float:
    """n' sin U' of the real on-axis marginal ray."""
    if seq is None:
        seq = rt.build_sequence(system, wavelength)
    if fo is None:
        fo = rt.first_order(system, seq=seq)
    b, _, _ = rt.trace_field_rays(
        system, 0.0, 0.0, np.array([0.0]), np.array([1.0]), seq=seq, fo=fo, clip=False
    )
    if not b.valid[0]:
        raise ValueError("The marginal ray cannot be traced")
    axis = seq.image_rotation[:, 2]
    cos_u = abs(float(np.dot(b.directions[0], axis)))
    return seq.n_image * math.sqrt(max(0.0, 1.0 - cos_u * cos_u))


def vignetted_pupil(vignetting: Optional[tuple]) -> tuple:
    """(cx, cy, ax, ay): centre and semi-axes of the vignetted pupil ellipse
    for Code V factors (vux, vlx, vuy, vly), in normalised stop units."""
    if not vignetting:
        return 0.0, 0.0, 1.0, 1.0
    vux, vlx, vuy, vly = vignetting
    return (vlx - vux) / 2, (vly - vuy) / 2, (2 - vux - vlx) / 2, (2 - vuy - vly) / 2


#: Fractions of the pupil tried where the lens cannot pass its edge; 0 is
#: the chief ray.
_PUPIL_FRACTIONS = np.array([1.0, 0.95, 0.9, 0.8, 0.7, 0.6, 0.5, 0.35, 0.2, 0.1, 0.0])


def pupil_matrix(
    system: OpticalSystem,
    hx: float,
    hy: float,
    seq: rt.Sequence,
    fo: rt.FirstOrder,
    na: float,
    vignetting: Optional[tuple] = None,
) -> np.ndarray:
    """
    The 2 x 2 matrix M by which a displacement dp in the pupil (stop units)
    changes the image-space direction cosines: d(alpha, beta) = NA' M dp.

    Rays converge on the image from the other side of the pupil, so M is
    negative unless something (a relay) turns the image side of the pupil
    round; the sign makes the PSF and the OTF's phase the right way up.

    M is measured across the whole pupil, from the real rays at its edges
    along and across the field, not from the derivative at its centre: that
    keeps the on-axis scale NA' exactly and represents an aberrated pupil
    better. The rays are not clipped. Where the lens cannot pass the edge of
    the full pupil, the outermost ray it passes on that side is used.
    """
    cx, cy, ax, ay = vignetted_pupil(vignetting)
    r = math.hypot(hx, hy)
    s, c = (hx / r, hy / r) if r > 0 else (0.0, 1.0)
    # pupil directions along and across the field (columns), to the edge
    edge = np.array([[ax * s, ax * c], [ay * c, -ay * s]])

    def directions(q):
        """Direction cosines and success of the rays at the fractions q of
        the edge: +along, -along, +across, -across, for each q."""
        d = np.concatenate(
            [edge[:, [0]], -edge[:, [0]], edge[:, [1]], -edge[:, [1]]], 1
        )
        px = cx + np.outer(q, d[0]).ravel()
        py = cy + np.outer(q, d[1]).ravel()
        b, _, _ = rt.trace_field_rays(
            system, hx, hy, px, py, seq=seq, fo=fo, clip=False
        )
        alpha = (b.directions @ seq.image_rotation)[:, :2] * seq.n_image
        return alpha.reshape(-1, 4, 2), b.valid.reshape(-1, 4)

    q = np.ones(1)
    alpha, ok = directions(q)
    if not ok.all():
        q = _PUPIL_FRACTIONS
        alpha, ok = directions(q)
    first = np.argmax(ok, axis=0)  # the outermost ray that passes, per side
    a = alpha[first, np.arange(4)]
    span = np.array([q[first[0]] + q[first[1]], q[first[2]] + q[first[3]]])
    if not (ok.any(axis=0).all() and span.all()):
        raise ValueError("The pupil's edge rays cannot be traced for this field")
    return (
        np.stack([a[0] - a[1], a[2] - a[3]], axis=1) @ np.linalg.inv(edge * span) / na
    )


def defocused(
    system: OpticalSystem, defocus: float, wavelength: Optional[float] = None
) -> OpticalSystem:
    """The system with its image plane moved by ``defocus`` (m) along the
    direction of travel."""
    if not defocus:
        return system
    seq = rt.build_sequence(system, wavelength)
    position = system.image_plane.position + defocus * seq.image_direction
    return system.model_copy(update={"image_plane": ImagePlane(position=position)})


def wavefront_grid(
    system: OpticalSystem,
    field_fraction: float = 0.0,
    n: int = 64,
    wavelength: Optional[float] = None,
    defocus: float = 0.0,
    field_x: float = 0.0,
    vignetting: Optional[tuple] = None,
    coarser: Optional[WavefrontGrid] = None,
) -> WavefrontGrid:
    """
    OPD on an n x n pupil grid for the field point (``field_x``,
    ``field_fraction``), fractions of the object height. ``defocus`` moves
    the image plane along the axis (meters, in the direction of travel)
    before measuring. ``vignetting`` = (vux, vlx, vuy, vly) limits the pupil
    to Code V's vignetted ellipse; the grid stays in stop coordinates so the
    PSF and MTF scale is unchanged. ``coarser`` is the same wavefront on a
    coarser grid: only points beside one of its rays that passed are traced,
    since rays that cannot get through take the longest to give up on.
    """
    if wavelength is None:
        wavelength = system.analysis_settings.wavelength
    system = defocused(system, defocus, wavelength)
    seq = rt.build_sequence(system, wavelength)
    fo = rt.first_order(system, seq=seq)
    g = np.linspace(-1.0, 1.0, n)
    PX, PY = np.meshgrid(g, g)
    cx, cy, ax, ay = vignetted_pupil(vignetting)
    inside = ((PX - cx) / ax) ** 2 + ((PY - cy) / ay) ** 2 <= 1.0 + 1e-12
    if coarser is not None:
        near = binary_dilation(coarser.mask, np.ones((3, 3), dtype=bool))
        nearest = np.rint((g + 1.0) / 2.0 * (near.shape[0] - 1)).astype(int)
        inside &= near[np.ix_(nearest, nearest)]
    W = np.full((n, n), np.nan)
    w, ok, _ = rt.opd(
        system, field_x, field_fraction, PX[inside], PY[inside], seq=seq, fo=fo
    )
    vals = np.where(ok, w, np.nan)
    W[inside] = vals
    mask = np.isfinite(W)
    na = image_space_na(system, seq=seq, fo=fo)
    M = None
    if na > 0:
        try:
            M = pupil_matrix(system, field_x, field_fraction, seq, fo, na, vignetting)
        except ValueError:
            pass  # the wavefront itself does not need it
    return WavefrontGrid(PX, PY, W, mask, wavelength, na, field_fraction, fo, M)


@dataclass(frozen=True)
class PupilStatistics:
    """Integrals over the area of a field's pupil; 0 if no ray passes."""

    rms: float  # RMS wavefront error, piston and tilt removed (m)
    strehl: float  # |integral of P|^2 / (integral of |P|)^2


def without_piston_and_tilt(W, px, py, weights) -> np.ndarray:
    """W minus its weighted least-squares plane over the pupil points. Tilt
    only moves the image, so it is not a wavefront error."""
    A = np.stack([np.ones_like(px), px, py], axis=1)
    sw = np.sqrt(weights)
    plane = np.linalg.lstsq(A * sw[:, None], W * sw, rcond=None)[0]
    return W - A @ plane


def pupil_statistics(
    system: OpticalSystem,
    field_fraction: float = 0.0,
    wavelength: Optional[float] = None,
    defocus: float = 0.0,
    field_x: float = 0.0,
    vignetting: Optional[tuple] = None,
) -> PupilStatistics:
    """
    RMS wavefront error and Strehl ratio of one field (arguments as for
    :func:`wavefront_grid`), by Gaussian quadrature over the pupil.

    The number of rings follows the peak-to-valley of a first, coarse pass;
    with it the results are converged to about 1e-8 (1e-6 for strong
    aspheres or over 10 waves). Where surfaces block rays the rings cross an
    edge, and 40 of them or more are good to about 1e-3.

    The RMS has piston and tilt removed, as in the merit function. The
    Strehl ratio does not: it is the intensity at the reference (chief) ray's
    image point, so coma, which moves the peak away from it, lowers it.
    """
    from .fields import gaussian_pupil  # which imports this module

    if wavelength is None:
        wavelength = system.analysis_settings.wavelength
    system = defocused(system, defocus, wavelength)
    seq = rt.build_sequence(system, wavelength)
    fo = rt.first_order(system, seq=seq)
    chief = rt.chief_reference(system, field_x, field_fraction, seq, fo)
    cx, cy, ax, ay = vignetted_pupil(vignetting)

    def sample(rings: int):
        u, v, w = gaussian_pupil(rings)
        px, py = cx + ax * u, cy + ay * v
        W, ok, _ = rt.opd(
            system, field_x, field_fraction, px, py, seq=seq, fo=fo, chief=chief
        )
        ok = ok & np.isfinite(W)
        return W[ok], w[ok], bool(ok.all()), px[ok], py[ok]

    W, w, clear, _, _ = sample(10)
    if W.size == 0:
        return PupilStatistics(0.0, 0.0)
    rings = min(80, math.ceil(16 + 2.5 * float(np.ptp(W)) / wavelength))
    W, w, _, px, py = sample(rings if clear else max(rings, 40))
    w = w / w.sum()
    rms = math.sqrt(float(w @ without_piston_and_tilt(W, px, py, w) ** 2))
    amplitude = w @ np.exp(2j * math.pi * W / wavelength)
    return PupilStatistics(rms, float(abs(amplitude)) ** 2)


def _pupil_field(grid: WavefrontGrid, pad: int):
    """(pupil function, padded size, direction-cosine step on axis, map)."""
    n = grid.W.shape[0]
    N = pad * n
    P = np.zeros((N, N), dtype=complex)
    phase = np.where(
        grid.mask, 2.0 * math.pi * np.nan_to_num(grid.W) / grid.wavelength, 0.0
    )
    P[:n, :n] = grid.mask * np.exp(1j * phase)
    if not grid.na_image > 0:
        raise ValueError(
            "Image space is afocal (no image-space NA): the PSF and MTF "
            "in image-plane units are undefined"
        )
    if grid.pupil_map is None:
        raise ValueError("The pupil's edge rays cannot be traced for this field")
    d_alpha = 2.0 * grid.na_image / (n - 1)
    return P, N, d_alpha, grid.pupil_map


def frequency_shift(pupil_map: np.ndarray, angle: float) -> np.ndarray:
    """The pupil shift (x, y; stop units) that a frequency along the image
    direction ``angle`` (from +y toward +x) couples, per lambda nu / NA'."""
    return np.linalg.solve(pupil_map, [math.sin(angle), math.cos(angle)])


@dataclass
class PSFResult:
    # image-plane coordinates (meters) of the samples along the FFT's two
    # axes, centred. Off the y axis the FFT grid is sheared in the image:
    # sample (row j, column i) is at basis @ (i - N//2, j - N//2), which
    # these axes give only when basis is diagonal.
    x: np.ndarray
    y: np.ndarray
    intensity: np.ndarray  # (N, N), normalised so the unaberrated peak = 1
    basis: np.ndarray

    def points(self) -> tuple:
        """(X, Y), each (N, N): the image points of the samples."""
        n = np.arange(self.intensity.shape[0]) - self.intensity.shape[0] // 2
        i, j = np.meshgrid(n, n)
        B = self.basis
        return B[0, 0] * i + B[0, 1] * j, B[1, 0] * i + B[1, 1] * j

    @property
    def cell_area(self) -> float:
        """Image area of one sample (m^2)."""
        return abs(float(np.linalg.det(self.basis)))

    @property
    def window(self) -> float:
        """Radius of the largest circle inside the sampled image area."""
        rows = np.linalg.norm(np.linalg.inv(self.basis), axis=1)
        return 0.5 * self.intensity.shape[0] / float(rows.max())


def psf(grid: WavefrontGrid, pad: int = 4) -> PSFResult:
    """FFT point spread function of a wavefront grid."""
    P, N, d_alpha, pupil_map = _pupil_field(grid, pad)
    if pupil_map[1, 1] < 0:
        # rays converging on the image: the transform with the other sign,
        # so that the image coordinates still ascend
        pupil_map = -pupil_map
        F = np.fft.fftshift(np.fft.ifft2(P, norm="forward"))
    else:
        F = np.fft.fftshift(np.fft.fft2(P))
    I = np.abs(F) ** 2
    ideal_peak = float(grid.mask.sum()) ** 2
    I = I / ideal_peak if ideal_peak > 0 else I
    B = np.linalg.inv(pupil_map).T * grid.wavelength / (N * d_alpha)
    k = np.arange(N) - N // 2
    return PSFResult(k * B[0, 0], k * B[1, 1], I, B)


@dataclass
class MTFResult:
    frequency: np.ndarray  # cycles/m
    tangential: np.ndarray  # MTF along y (meridional)
    sagittal: np.ndarray  # MTF along x
    # 2 NA' / lambda, the cutoff on axis. Off axis a perfect lens reaches
    # zero at this times the pupil's scale in that direction (pupil_matrix).
    cutoff: float
    otf_tangential: np.ndarray  # complex
    otf_sagittal: np.ndarray


def otf(
    grid: WavefrontGrid, frequencies, azimuth: float = 0.0, pad: int = 2
) -> tuple[np.ndarray, np.ndarray]:
    """
    Complex OTF (tangential, sagittal) at ``frequencies`` (cycles/m): the
    normalised autocorrelation of the pupil function, zero where the shift
    leaves the pupil grid. The tangential direction is +y rotated by
    ``azimuth`` toward +x. The sign is that of the integral of
    PSF(r) exp(+2 pi i nu . r), r from the chief ray's image point.

    A frequency is rarely a whole number of pupil samples off axis. The OTF
    is therefore summed from the PSF at the frequency itself, which gives the
    autocorrelation exactly at whole samples and its band-limited
    interpolation between them. Interpolating the complex OTF linearly
    instead would lower its modulus wherever its phase turns from sample to
    sample, as it does with coma or any other shift of the image.
    """
    P, N, d_alpha, pupil_map = _pupil_field(grid, pad)
    spread = np.abs(np.fft.fft2(P)) ** 2
    spread /= spread.sum()
    m = np.fft.fftfreq(N)  # the PSF's sample numbers, centred on 0, over N
    n = grid.W.shape[0]
    f = np.asarray(frequencies, dtype=float)

    def along(angle: float) -> np.ndarray:
        shift = frequency_shift(pupil_map, angle) * grid.wavelength / d_alpha
        lag_x, lag_y = f * shift[0], f * shift[1]  # in pupil samples
        kernel_x = np.exp(2j * math.pi * np.outer(m, lag_x))
        kernel_y = np.exp(2j * math.pi * np.outer(m, lag_y))
        values = np.sum(kernel_y * (spread @ kernel_x), axis=0)
        inside = np.maximum(np.abs(lag_x), np.abs(lag_y)) <= n - 1 + 1e-9
        return np.where(inside, values, 0.0)

    return along(azimuth), along(azimuth + math.pi / 2)


def mtf(grid: WavefrontGrid, pad: int = 2, azimuth: float = 0.0) -> MTFResult:
    """
    The MTF along the tangential and sagittal frequency directions (see
    :func:`otf`) up to the cutoff, at one frequency per pupil sample. The
    tangential direction is +y rotated by ``azimuth`` toward +x (the image
    direction of the field point for a field off the y axis); azimuth 0
    gives the y (tangential) and x (sagittal) axes.
    """
    n = grid.W.shape[0]
    # on axis, a shift by k pupil samples is the frequency k * d_alpha / lambda
    d_alpha = 2.0 * grid.na_image / (n - 1)
    freq = np.arange(n, dtype=float) * d_alpha / grid.wavelength
    cutoff = 2.0 * grid.na_image / grid.wavelength
    tan, sag = otf(grid, freq, azimuth, pad)
    return MTFResult(freq, np.abs(tan), np.abs(sag), cutoff, tan, sag)


def mtf_at(result: MTFResult, frequency: float, direction: str = "tangential") -> float:
    """MTF at a frequency (cycles/m) by linear interpolation."""
    curve = result.tangential if direction == "tangential" else result.sagittal
    if frequency >= result.cutoff:
        return 0.0
    return float(np.interp(frequency, result.frequency, curve))
