# Optics Reference

This document describes the optical conventions, formulas, and assumptions used in Kestrova.

## Sign Convention

The project uses the **optics sign convention** (as used in optical design software like Zemax):

- Light travels from left to right along the z-axis.
- Ray heights above the optical axis (y-axis) are positive.
- Ray angles measured counterclockwise from the optical axis are positive.
- Object distance (s): **NEGATIVE** if the object is to the **left** of the lens.
- Object distance (s): **POSITIVE** if the object is to the **right** of the lens.
- Image distance (s'): **NEGATIVE** if the image is to the **left** of the lens.
- Image distance (s'): **POSITIVE** if the image is to the **right** of the lens.
- Focal length (f): positive for **converging** lenses, negative for **diverging** lenses.

## Unit System

- All internal calculations use **SI base units**: meters (m) for length, radians (rad) for angles.
- The UI displays values in millimeters (mm) and degrees for convenience.
- The `optics/units.py` module is the single source of truth for unit conversions.
- Supported length units: nm, μm (um), mm, cm, m, km.
- Supported angle units: rad, deg, mrad.

## Fundamental Equations

### Thin Lens Equation

```
1/f = 1/s' - 1/s
```

Where:
- f = focal length
- s = object distance (NEGATIVE if object is to the left)
- s' = image distance (POSITIVE if image is to the right)

Solved for image distance:
```
s' = f * s / (s + f)
```

Example: Object at 2f to the left (s = -2f), image at 2f to the right (s' = +2f):
```
1/f = 1/(2f) - 1/(-2f) = 1/(2f) + 1/(2f) = 1/f  ✓
```

### Magnification

```
m = s' / s
```

- Negative magnification means the image is **inverted**.
- |m| > 1 means the image is **larger** than the object.
- |m| < 1 means the image is **smaller** than the object.

Example: Object at 2f to the left, image at 2f to the right:
```
m = (2f) / (-2f) = -1  ✓ (inverted, same size)
```

### F-number

```
F/# = f / D
```

Where D is the aperture diameter. F/2 means the focal length is twice the aperture diameter.

### Numerical Aperture

```
NA = n * sin(θ)
```

Where:
- n = refractive index of the medium (1.0 for air)
- θ = half-angle of the cone of light entering/exiting the lens

### Effective Focal Length (Two-Lens System)

```
1/f_eff = 1/f1 + 1/f2 - d/(f1*f2)
```

Where d is the distance between the two lenses.

## Ray Transfer Matrix (ABCD Matrix) Method

Rays are represented as vectors [y, θ] where y is height and θ is angle.

### Free-space propagation over distance d:

```
[y']   [1  d] [y]
[θ'] = [0  1] [θ]
```

### Thin lens with focal length f:

```
[y']   [1   0] [y]
[θ'] = [-1/f 1] [θ]
```

The overall system matrix is the product of individual matrices, applied left-to-right as the ray travels.

### Effective focal length from system matrix:

If M = [[A, B], [C, D]], then:
```
f_eff = -1 / C
```

## Lens Data (surface prescription)

The aperture of a lens is given one way, and the stop is sized to it by a
paraxial trace at the reference wavelength (`APERTURE_KINDS`):

| Aperture                  | What is held                                                                    |
| ------------------------- | ------------------------------------------------------------------------------- |
| Stop size                 | The stop's semi-diameter; used when nothing else is given                       |
| `entrance_pupil_diameter` | The entrance pupil's diameter D                                                 |
| `image_f_number`          | f / D, whatever the object distance                                             |
| `working_f_number`        | 1 / (2 n' tan U'), of the cone at the image                                     |
| `image_na`                | n' sin U', of the cone at the image                                             |
| `object_na`               | n sin U, of the cone at the object (finite object); works when the pupil is at infinity |

The two F-numbers are the same only for an object at infinity, in air: at
1:1 the working F-number is twice the other. U and U' are the angles of the
paraxial marginal ray. Real rays are aimed at the edge of the stop, so with
pupil aberration the real cone differs slightly. The aperture is held as the
lens changes (editing, optimizing, zooming). Tolerances and temperature do
not resize the pupil: they start from the entrance pupil diameter it gives.

`optics/lens_data.py` holds the Code V / Zemax style prescription: an
ordered list of surfaces, each with a thickness to the next surface, so a
change of one thickness moves everything after it. Thicknesses after a
mirror are negative. Parameters can be variables (for the optimizer),
solved (thickness from a marginal or chief ray height; radius from a ray
slope or an F-number) or picked up from another surface
(`scale * source + offset`). Solves use the engine's own paraxial trace;
they and pickups are re-applied in surface order until nothing changes.
Unset semi-diameters are the largest real-ray height at the surface over
the pupil edge at the axial and full fields for all wavelengths. A lens
converts to the engine's internal component model (and back) without
changing the optics.

Surface types (each on a base conic, `radius` 0 = flat, unless noted):

| Type | Sag beyond the conic | Parameters |
|---|---|---|
| standard | none | |
| even asphere | A4 r^4 .. A20 r^20 | `asphere_4` .. `asphere_20` |
| odd asphere | the even terms plus A3 r^3 .. A19 r^19 | `asphere_3` .. `asphere_19` |
| Q asphere | Forbes Qbfs (best-fit sphere) or Qcon terms over `norm_radius` | `q_0` .. `q_12` |
| toroid | the y-z conic swept about an axis parallel to y at `radius_x` (0 = cylinder) | `radius_x` |
| Zernike | standard (Noll) Zernike terms over `norm_radius` | `z_1` .. `z_37` |
| XY polynomial | C_ij (x/R)^i (y/R)^j, 1 <= i + j <= 10, R = `norm_radius` | `x<i>y<j>` |
| diffractive | phase c_1 r^2 + c_2 r^4 + .. (radians) in `diffraction_order` | `phase_2` .. `phase_20` |

plus paraxial (ideal lens), coordinate break and engine component. All the
named terms can be variables or pickups. Mirrors can take any of these
shapes except diffractive (a reflection grating is not supported yet). A diffractive surface adds
(m lambda / 2 pi) grad(phi) to the tangential component of n d at its
(curved) base surface, so its paraxial power -c_1 m lambda / pi adds to the
base surface's refraction. Paraxial data of a surface without rotational
symmetry (toroid, Zernike, XY polynomial) use its y-z section; Seidel sums
list such surfaces as unsupported.

Every surface can also carry a central circular obscuration and a
rectangular or elliptical clear aperture (half-widths in x and y) besides
its circular semi-diameter; rays outside are vignetted in every analysis.
The aperture stop stays circular. A chief ray stopped by an obscuration
still serves as the wavefront reference.

### Tilted and decentered surfaces

A **coordinate break** is a row without a surface that moves everything after
it. Any other row can be tilted and decentered **by itself**
(`optics/placement.py`), and says with `axis_after` where the axis goes then:

- **`return`** (decenter-and-return, the default): the axis after the surface
  is the one before it, as if the surface had not been moved. The thickness
  after it is measured along that axis from where the undisturbed vertex was.
- **`bend`** (mirrors only): the axis goes on from the mirror's own vertex,
  along the reflection of the axis that came in. A fold mirror is then one
  row, and not a mirror between two coordinate breaks.

**The move**, the same as a coordinate break's. In the axes before the surface
(x, y, z), D = (`decenter_x`, `decenter_y`, `decenter_z`), and
T = Rz(`tilt_z`) Ry(`tilt_y`) Rx(`tilt_x`): the tilt about x acts first, each
by the right-hand rule about the axes before the surface. So a positive
`tilt_x` turns +y towards +z, clockwise in a drawing with z to the right and y
up. `break_order` gives the order:

| `break_order`                    | The vertex is at | The surface's axes are |
| -------------------------------- | ---------------- | ---------------------- |
| `decenter_then_tilt` (default)   | D                | T                      |
| `tilt_then_decenter`             | T D              | T                      |

**Return.** Written with breaks: one before the surface with D and T, and
after it their inverse, which undoes them in the reverse order (decenter then
tilt is undone by tilting back, then decentering back). The engine does not
undo anything: it keeps the axis as it was, so nothing is lost to rounding.

**Bend.** The axes after the mirror are the mirror images of those before it,
with z reversed, because light travels towards -z after a mirror and
thicknesses are negative there. With n the mirror's normal (T's z axis) and
H = 1 - 2 n nᵀ, that is H diag(1, 1, -1), which equals

T S Tᵀ S, S = diag(-1, -1, 1).

- For a tilt about x or y alone this is the same tilt again (T T): a mirror at
  45° turns the axis by 90°.
- Turning a mirror in its own plane (`tilt_z`) does not turn the axis.
- For tilts about several axes it is not the same tilt again. ray-optics'
  `bend` does apply it again, so the two then differ.
- Every decenter of the mirror stays with the axis: it goes on from the vertex.

Only a mirror can bend the axis (a lens with another surface that does is
refused): where refracted light goes depends on the index and so on the
wavelength. Use a coordinate break to follow a prism.

**First-order data** ignore tilts and x and y decenters, as they do for
coordinate breaks: the focal length, the pupils and the solves are those of the
unfolded, centred lens. A z decenter counts, as it moves the surface along the
axis. For a system far off axis, such as US 4,265,510, they describe the
parent system and not the image of the field used.

**Elsewhere.** Everything that traces rays goes through these frames. Results
"at a surface" (footprints, ray targets) are in the surface's own axes. In
tolerancing the errors of a moved surface act in its own axes about its own
vertex, and the axis after it stays where the design has it. At temperature a
surface's own decenters grow with the mount. Two surfaces of one glass element
that are moved apart from each other (a wedge) are traced but not drawn as a
solid; the drawing, STEP and IGES files say so.

**Files.** `.seq` and `.zmx` files get the equivalent coordinate breaks, with a
warning that names the surfaces: reading the file back gives the same rays, but
rows for the breaks. A tilt or decenter that is a variable or a pickup becomes a
fixed value, which the warning says too. In a `.seq` file only coordinate
breaks are read; a decenter on a surface with power is ignored, with a
warning.

`tests/test_tilted_surfaces.py` compares all this with the same systems written
with coordinate breaks and with closed forms, and
`tests/test_reference_tilts.py` with ray-optics and Optiland.

### Reference lenses

`optics/reference_lenses.py` holds published designs with the results
their sources report, and `tests/test_reference_lenses.py` checks the
engine against them. The app offers them as samples.

| Lens | Source | Checked |
|---|---|---|
| Geiser triplet, f/4, 50 mm | Sasian, OPTI 517, via ray-optics | EFL, BFL, FFL, pupils, paraxial ray heights, Seidel S-I..S-V on every surface, wavefront coefficients: all to the printed digits |
| Cell-phone lens, f/3.5 (US 7,535,658) | ray-optics | First-order data; three exact rays (marginal, skew, off-axis chief) through 8 odd/even aspheres: every intersection, sag and direction cosine to the printed digits |
| Double Gauss, f/1.7 (US 2,784,643) | Smith, *Modern Lens Design*, via COMSOL | EFL 100.2 mm within 0.05 %; axial minimum-RMS focus 0.186 mm vs. COMSOL's 0.180 mm |
| Field-flattened Petzval, f/2.4 | Kidger, *Fundamental Optical Design*, via COMSOL | EFL within 0.8 % (glasses substituted) |
| Hubble Space Telescope | COMSOL model; STScI | EFL 57.6 m and f/24 within 0.01 %; spherical aberration and coma cancel between the mirrors |

The surface types and apertures are checked against closed-form results
in `tests/test_surface_types.py`: the Forbes Q polynomials against Forbes'
recurrence (Opt. Express 18, 19700 (2010)), Zernike terms against their XY
polynomial expansions, a tilted XY plane against Snell's law at a wedge,
the diffractive surface against the grating equation and its Abbe number
(-3.45), and the MTF of an obscured perfect lens against O'Neill's
annular-pupil MTF and of a square pupil (1 - v/a) to 1e-3.

Hopkins direct integration handles blocked parts of the pupil
(obscurations, shaped apertures, vignetting by any surface) by splitting
its quadrature at their edges: each Gauss line across the pupil overlap is
divided where rays start or stop passing (found by probing and bisection),
and the lines are grouped into panels wherever the number of unblocked
pieces changes, so no Gauss rule straddles an edge. All frequencies are
integrated together.

The ray-optics comparisons are against an independent program tracing
the same prescription, so they test the engine to the last printed digit.
The designers' focal lengths are for their original glasses, which the
tabulated copies replace with catalogue equivalents, so they hold to about
1 %.

### Diffraction MTF

The MTF is the modulus of the optical transfer function, the normalised
autocorrelation of the pupil function P = A exp(i 2 pi W / lambda) over the
real-ray wavefront W. Kestrova computes it two independent ways
(`optics/pupil.py`, `optics/mtf_analysis.py`):

- **FFT**: P sampled on a square grid in normalised stop coordinates,
  zero-padded, autocorrelated by FFT and sliced along the tangential and
  sagittal directions. Fast; its accuracy is limited by the grid.
- **Hopkins direct integration** (Hopkins 1957): for each frequency, the
  overlap integral (1/A) of P(p + s/2) P*(p - s/2) over the lens-shaped
  overlap of the pupil and its shifted copy, by Gauss-Legendre quadrature.
  No grid and no aliasing. The overlap is split at its kink and its
  square-root ends are mapped away, so the quadrature converges to
  round-off; the number of nodes follows the wavefront's peak-to-valley.
  W is a polynomial (Chebyshev products up to order 30) fitted to several
  hundred traced rays and compared with 144 others. The largest misfit
  was larger than the error in the MTF in every case tried. Where it exceeds 1e-3
  waves, or a surface blocks rays, W is traced at the quadrature points
  themselves, which is hundreds of times slower.

The default, "auto", is Hopkins on the fitted wavefront, and the FFT where
that is not possible. Beyond about 21 waves of peak-to-valley the integral
is not resolved, nor is the FFT where W changes by half a wave between
samples; the result then says `resolved: false`.

On axis a shift of one pupil diameter corresponds to the cutoff
2 NA' / lambda. Off axis the pupil is foreshortened, differently along and
across the field, so the shift is scaled by the matrix M that relates pupil
coordinates to direction cosines, d(alpha, beta) = NA' M d(px, py), taken
from the field's own edge rays; the PSF is scaled by it too. M is negative
where rays converge on the image from the other side of the pupil (every
lens but a relay), which puts the PSF the right way up.
For an aberration-free circular pupil both methods match
(2/pi)(acos x - x sqrt(1 - x^2)), x = nu / nu_c: Hopkins to 1e-9 with
32 nodes per axis, the FFT to about 3e-3 on a 64-sample grid. With a
quarter wave of defocus both agree with the analytic defocus OTF to 2e-3.
Polychromatic MTF is the modulus of the weighted sum of each wavelength's
complex OTF. Each is computed about its own chief ray, so in the sum it is
turned by exp(2 pi i nu d), d the distance along the frequency's direction
from the reference wavelength's chief ray to its own: lateral colour lowers
the MTF.

**PSF and energy.** The PSF is the FFT of the pupil function; for several
wavelengths each is shifted by its chief-ray position (lateral colour),
normalised to unit energy and weighted. Encircled and ensquared energy are
summed on each wavelength's native FFT grid about the polychromatic
centroid; for an aberration-free pupil they match 1 − J0² − J1² to about
1.5 % (the square pupil grid approximating the circle). The FFT window
spans about ±26 Airy radii for a 64-sample pupil: a blur wider than that
(strongly aberrated lenses) is flagged rather than silently wrapped around.

**Field plots.** Distortion is the real chief-ray height relative to the
paraxial height (for a largest field of 90° or more, to
[f·θ](#field-angles-also-of-90-degrees-and-more)); F-θ distortion (object at infinity) is relative to f·θ, so
an ideal lens, which maps f·tanθ, shows (tanθ − θ)/θ. Lateral colour is
each wavelength's real chief-ray height minus the reference wavelength's,
in the reference paraxial image plane.

**Line and edge spread.** The line spread function (LSF) is the PSF summed
along a line; its Fourier transform is the OTF. `optics/line_spread.py`
calculates it from the same wavefront as the MTF, without a PSF grid:

- where every ray passes, by Parseval's theorem from the fitted wavefront,
  LSF(s) = ∫ dv |∫ P(u, v) exp(−2πi u s / c) du|² / (πc), with c the shear
  of the pupil per unit of frequency (the same as the MTF's);
- where rays are blocked, as the inverse transform of the FFT's OTF;
- where the image is more than about 300 fringes wide, as the light of
  240,000 rays per wavelength (`resolved: false`, method "geometric"). Its
  transform matches the MTF at low frequencies only. The steps are no
  finer than half an Airy radius: at a caustic the line of rays alone is
  infinitely sharp, so a width of about that is a limit.

Tangential is the spread along the field direction. Positions are from the
reference wavelength's chief ray, and lateral colour is included. For a
perfect circular pupil the LSF is (3π/8) H₁(2v)/v² of its peak
8ν_c/(3π), v = 2πNA′s/λ, H₁ the Struve function. The edge spread is the
running integral.

**Distortion grid.** Field points whose ideal images form a square grid,
the corners at full field, are traced by their real chief rays at one
wavelength (the reference one unless another is given) to the paraxial
image plane, where distortion is also measured above. The ideal image is
the paraxial one: h′ = f·tanθ along each axis, or the magnification times
the object. Kestrova takes f and the magnification from first-order data;
Optiland takes its scale from a real ray next to the axis, which agrees to
1e-10. The other choice, F-θ, puts the ideal point at the radius f·θ in
the direction of the field, and is the only one for a largest field of 90° or
more. (Optiland applies f·θ to each axis by itself,
which is the same on the axes only.) The distortion of a point is the
radial one, (r − r₀)/r₀, so the grid's corners have the full-field value
of the distortion curve. Chief rays that fail are left out and counted.

**Footprint.** `optics/footprint.py` traces each beam over the field's
vignetted pupil, on rings of equal steps, and gives the points on a
surface in the surface's own coordinates, tilted or decentered with it. A
ray's fate is the first surface that stops it: an aperture, or a failure
(a miss or total internal reflection). The outline is the rim of the
pupil. Shares are of the pupil's area. Apertures are those sized for all
configurations.

**Through focus.** The best focus at a given frequency lies between the
paraxial focus and beyond the minimum-RMS-wavefront focus; for an
uncorrected lens these are far apart and the MTF can have several local
peaks. The default scan therefore searches that whole region coarsely and
then scans +-4 lambda N'^2 about the highest point, following the peak if it
lands on an edge. For a corrected lens this reduces to +-4 lambda N'^2
about the image plane.

### Huygens PSF and MTF

`optics/huygens.py` adds up the wavelets of the traced rays on the image
surface itself. The PSF and MTF above work from the pupil and make two
approximations that this one does not: that a ray's direction in the image
depends linearly on its place in the stop, and that equal parts of the stop
are equally bright in the image.

**What is summed.** Ray j lands at P, travels along the unit vector s, has the
optical path L there and starts its wavelet where it leaves the exit pupil, at
E = P − s/k. At a point r of the image surface

    U(r) = Σ w / (k|r − E|) · exp(2πi [L + n(|r − E| − 1/k)] / λ),

n the index of the image space: the Kirchhoff integral over the exit pupil. For
a telecentric lens k = 0 and the wavelets are plane waves, exp(2πi [L + n s·(r −
P)]/λ): the Debye integral. That is also the limit for any lens whose exit
pupil is far away for its blur, so 1/k rarely matters.

- **Exit pupil.** The chief rays of neighbouring fields run through the centre
  of the exit pupil, so k is by how much they turn over how far they move on
  the image, both across the ray. That holds off the axis and for tilted
  surfaces, where paraxial data do not. Off the axis a lens images its stop at
  two distances, as it does an object; the sum uses their mean, and the other
  end enters the error estimate.
- **Weights.** w = √(dE/dp · dΩ/dp) dp, for the light dE that enters through the
  part dp of the stop and the solid angle dΩ it fills in the image space, seen
  from the image. dE is the area of the incoming wave for an object at infinity,
  and the projected solid angle (cosθ dΩ, a Lambertian object) for a near one.
  Both derivatives come from neighbouring rays. For a lens that obeys the sine
  condition w = dp/√cosθ, the aplanatic factor of Richards and Wolf; for a
  paraboloid the amplitude per solid angle is 2/(1 + cosθ).
- **No other obliquity factor.** The intensity is |U|², the energy density of
  the scalar field, not the flux through the surface (which has another cosθ).
- **Blocked rays** have no wavelet; vignetting factors limit the pupil as
  elsewhere. Coatings and absorption are not included.

**Sampling the pupil** is Gaussian quadrature: rings at the Gauss-Legendre
nodes of r², evenly spaced spokes. About 0.65 rings per turn of the phase
across the pupil, plus 8, are enough for round-off. Where a surface blocks rays, the
ends of the open part are found by bisection along every spoke and the nodes
lie between them. The PSF at 33 × 33 points is then calculated with a quarter
more rings, and the sampling refined until it changes by less than 1e-4.

**The image grid** lies on the image surface, in the plane that touches it
where the reference wavelength's chief ray lands (the origin), with the image
surface's own x and y axes. On a tilted image surface these run in the tilted
plane. For a curved one (the option `image_radius_mm`, positive with its centre
on the +z side; a lens has a flat image surface) they are turned with the
surface, and the points lie on the sphere. All distances and frequencies are
measured in that plane.

**Normalisation.** Each wavelength's PSF is divided by its whole light, which
the rays give without a grid (Parseval: λ²/n² Σ dE/cosθ, θ to the surface's
normal), and weighted. All wavelengths share one grid, so lateral colour is in
it. The Strehl ratio is the intensity at the wavelength's own chief-ray point
over (Σw)², that of the same rays all in step. `peak_strehl` is the same for the
highest point of the polychromatic PSF.

**The MTF** is the Fourier transform of the PSF along the tangential and
sagittal directions of the other methods. The grid has 1.1 (ν_c + ν) points per
unit length, ν_c the highest frequency the ray directions allow and ν the
highest one asked for, so what the grid folds back lands beyond ν. It reaches 24
Airy radii further than any ray and ends in a smooth taper. The light outside it
is known, because the total is, and is put back as light that falls off as the
cube of the distance in the directions of the outermost light on the grid. Left
out, as other programs do, it costs 0.02 of the MTF on 128 points.

**Error estimate.** `error` is the largest change of the curves with more rays,
with three quarters of the grid, with the light outside sent evenly in every
direction, and with the exit pupil at its other distance. Over 0.005 (for a PSF,
of its peak) `resolved` is false and a warning says so. An image too wide for
the sum, from about fifty periods of its finest detail or a hundred Airy radii,
is refused with a message, as are afocal lenses and fields without light. If the
chief ray cannot be traced, positions are from the middle of the light, with a
warning.

**When to use it.** The pupil methods are exact enough for slow lenses with an
image surface square to the light. Prefer the Huygens sum

- for a tilted image surface: their scale is off by up to NA·tan(tilt)/2;
- for a fast lens: with a paraboloid they are off by 0.02 of the MTF at NA 0.5
  and 0.2 at NA 0.9;
- off the axis of wide-angle lenses and with strong pupil aberration.

The result includes the largest difference from the pupil's MTF, so nothing has
to be guessed. Through focus, across the field, in optimization and in
tolerancing the MTF is still the pupil's.

**Scalar.** Light is treated as one component of the field. A vectorial
calculation (Richards and Wolf, for a lens that obeys the sine condition) makes
the spot of unpolarized light wider at half maximum by 1 % at NA 0.3, 3 % at 0.5,
6 % at 0.7 and 13 % at 0.9; for linearly polarized light, along the
polarization, by 2, 6, 14 and 32 %. From about NA 0.5 on, treat the last digits
accordingly.

### Tolerancing

`optics/tolerancing.py` tolerances a prescription the way Code V's TOR
does.

**Tolerance types** (Code V names):

- **DLF (radius in fringes):** changes the exact conic sag at the test
  diameter by Nλ/2.
- **DLN, DLV (index and Abbe number):** use a perturbed glass,
  `PERTURB:<glass>:<dn>:<dVd>`, with n'(λ) = nd + dn + k(n(λ) − nd). This
  shifts nd and Vd exactly and keeps the catalog's partial dispersions.
- **Decenters and tilts:** a coordinate break before the surfaces and its
  exact inverse after them (Rx(−tx) then Ry(−ty), with the origin returned
  to the axis). Element tilts pivot on the first vertex.
- **DFA, DFS (irregularity, astigmatic and rotationally symmetric):**
  Kestrova's own names; see below.

**Irregularity** is the departure of a surface from its shape besides the
power error, in fringes, peak to valley. As for DLF a fringe is λ/2 of sag, what
an interferometer or a test plate shows in reflection (double pass), at
`test_wavelength` (546.07 nm unless given) over `test_diameter` (the surface's
clear aperture unless given). With ρ = r / (half that diameter) and N fringes
the surface becomes z(x, y) + δz:

| | δz | RMS over the aperture, piston removed |
|---|---|---|
| DFA | (Nλ/4) ρ² cos 2(θ − φ) | Nλ/(4√6) |
| DFS | 2Nλ (ρ⁴ − ρ²) | Nλ/(3√5) |

- Between its highest and lowest point each spans Nλ/2. Neither has power:
  the sphere that fits best by least squares is the same as without the error,
  so it adds nothing to DLF. The vertex stays where it is. A positive DFA is
  highest along φ, from x toward y; a positive DFS is lowest at ρ = 1/√2.
- δz is along the axis, not along the normal, as a radius error is counted too.
  Where the surface is steep, by an angle α, an interferometer along the normal
  sees δz cos α.
- ISO 10110-5 separates power, irregularity and rotationally symmetric
  irregularity. The two shapes here, the lowest of each sort, are Kestrova's
  choice. They leave out higher orders (rings of a polishing tool, a turned
  edge), which have steeper slopes for the same fringes.
- **The direction φ is random** and even over all, one for a build and the
  same at every zoom position. The estimate has two numbers for a DFA, its
  parts N cos 2φ and N sin 2φ, which add up exactly to the error along any
  direction. The table of sensitivities has the lens traced with the error along
  the direction that does most harm (`orientation`), and inverse limits keep the
  budget along every direction. A tolerance with an `orientation` of its own
  keeps it.
- The surface is traced with δz in its equation, exactly, also on aspheres,
  toroids and mirrors: in the table, in the check and in `monte_carlo`. Only the
  estimate is of second order, as for every tolerance. The best focus moves, the
  first-order properties (focal length, pupils) stay the design's.
- The error belongs to a build and is in no file format: such a lens cannot be
  saved as a prescription.

At the stop of a plane plate the wavefront error is (n − 1) δz, and at a
mirror 2 δz: `test_irregularity` finds that within 1e-4, and the estimate
within 1 % of the spread of exact builds for a triplet, a phone lens and the
Hubble telescope. Optiland traces the same shapes as polynomials
(`test_reference_tolerances`, VALIDATION.md).

The default tolerances have no irregularity, so results with them are what
they were. `default_tolerances(lens, irregularity=1.0)` adds a DFA to every
surface of glass and every mirror, `symmetric_irregularity` a DFS; one fringe
goes with the default power of 3 fringes.

**Performance** is by default the RMS wavefront error with piston and tilt
removed, over the field table and wavelengths, on a Gaussian pupil
quadrature. Any merit target can be measured instead
(`optics/tolerance_metric.py`), at one field, averaged over the field table
by its weights (RMS values as a root mean square), or at its worst field. A
larger MTF is better, a smaller RMS spot or wavefront. For other targets a
limit says which way: a least value alone means more is better, a largest
value alone means less is. Without either, any departure from the nominal
value is a loss, and the percentiles are of its size.

**Compensators** minimise the RMS wavefront over the whole field, whatever
is measured, in the sensitivities, the estimate and the exact Monte Carlo
alike. That is how a lens is focused on its whole image, it is defined where
no focus improves the metric (a focal length), and an MTF at one field is not
improved by defocusing the others. A lens focused on its MTF would do a
little better than reported.

They are the back focus, any other thickness, and what a shop does to
**centre** a lens: an element, a group or a mirror moved sideways
(`decenter`) or tilted (`tilt`, about the vertex of its first surface), and
the image plane tilted (`image_tilt`). The last three have two adjustments
each, along or about x and y. All are set jointly by least squares, each
within its own limit. The cross terms below, of an error with a compensator
and of two compensators, cover them too.

- **All sides of the field.** The field table of a centred lens usually lists
  points on one side of the axis, which stand for the whole field. A build with
  tilts and decenters has no such symmetry. Centred for the listed side alone,
  it would tilt the image to follow the field curvature there and spoil the
  other side. So as soon as a compensator centres something, the points that the
  listed ones stand for are added, for the compensators and for the metric: at
  90, 180 and 270 degrees when the fields lie on one line through the axis of a
  centred lens, and otherwise the mirror images across the planes in which the
  lens is symmetric. A point shares its weight with its images, so the nominal
  averages do not change. `whole_field` turns this on without such a
  compensator, or off. A run that only refocuses keeps the fields as listed, as
  before: errors on the other side of the axis are then not seen. A lens
  whose design is itself tilted has to list the fields on both sides of the tilt:
  nothing stands for them.
- **Adjustments that do the same, or nothing.** A sphere moved sideways and one
  turned about its centre are the same, and least squares alone would find huge
  moves that cancel. For the nominal lens the combinations of the centring moves
  are found (principal axes, each move scaled to the same effect, less what the
  thicknesses can do) that achieve less than a twentieth of what their moves do
  by themselves. These are held at zero: of all settings that do the same, the
  one that moves least is taken, and the result names the compensators that
  share (`same_as`). If one of them reaches its limit the other goes on. A
  compensator that changes the wavefront by less than 1e-4 waves over 1 mm or 1
  degree stays where it is (`idle`). What is held is chosen once for a run, so
  the estimate and the traced builds agree on it. A combination that is held
  could still have gained a little, so the result errs on the safe side.
- **Give the focus too.** Without a back focus or thickness a decenter or a
  tilt is used to refocus: it changes the path by the second order of the move,
  and goes far to do so. That is the true minimum of what was asked.

The result says how far each one moved from its nominal setting, typically
(RMS) and at most, and in what share of the builds it was at its limit.

**Fields that do not pass the whole pupil.** At the edge of the field of many
lenses the outer rays miss a surface or reflect totally, whatever the clear
apertures. The pupil of such a field is reduced to the ellipse (Code V's
vignetting factors) that the lens passes as designed and at every tolerance
limit, with a margin of 2 % of the pupil, and every trace of the run uses it.
The result lists these fields. A limit that alone costs more than a quarter
of a field's pupil is an error naming the tolerance. A stop or cover touching
the back of an element is moved 1 µm away, so that the element can tilt.

**The fast method** traces each tolerance at ±limit and each compensator by
central differences. This gives a model of the wavefront residual vector
to second order in the tolerances and the compensators, with the products of
every two of them. Compensators are fitted by bounded least squares. The
predicted distribution comes from Monte Carlo on the model.
`tolerancing.monte_carlo` is the exact reference. On a cemented achromat
with five times the default tolerances, the two agree within the sampling
noise of the exact run (mean 0.1118 vs 0.1117 waves, 84 % level 0.140 vs
0.135).

**Cross terms.** Two errors together do more, or less, than the sum of each
alone: a tilt undoes a decenter, two spaces defocus twice. There are
thousands of pairs on a zoom lens, but none has to be traced, or picked:

- The cross term of the errors j and k is how much j changes the derivative of
  the wavefront by k. By Fermat's principle that derivative follows from the
  rays of a lens as it is: a surface moved by **m** adds
  (n **u** − n′ **u**′) · **m** to the path of a ray that meets it with the
  directions **u** and **u**′, and a change dn of the index adds dn times the
  length in the glass. So the rays of the lens with the error j, at each of
  its limits, give the terms of j with all others.
- The same sum g is the generating function of the ray's displacement: seen
  from object space an error moves it by −∂g/∂p and turns it by ∂g/∂q. That
  gives what the error does at the ends: at the chief ray's image point and
  the exit pupil, which carry the reference sphere, and at the stop, whose
  points name the rays. The derivatives are differences between neighbouring
  rays.
- With K tolerances and n compensators this takes 2 (K + n) lenses more. The
  terms of an error and a compensator, and of two compensators, come with it.

Pairs traced directly agree within about 1 % (`test_tolerance_pairs`). As a
check, the derivative of the lens without errors is compared with the traced
one for every tolerance. Where they differ by more than a tenth (behind an
ideal lens off axis, or at 89° in a fisheye, where rays graze the first
surface) the products of that tolerance are left out, and the result names it
(`without_cross_terms`).

What remains are products of three errors and more. They count where the
errors are large for the lens, and there the estimate can still be poor. Over
25 lenses with their default tolerances, 100 builds each, estimated and traced
exactly (December 2026):

| | RMS wavefront, before | with cross terms | MTF, before | with cross terms |
|---|---|---|---|---|
| One build, RMS error over the spread, median | 2.1 % | 0.08 % | 3.8 % | 0.5 % |
| Lenses where that is below 5 % | 16 | 19 | 14 | 18 |
| Lenses where it is above 25 % (poor) | 6 | 2 | 6 | 4 |
| Error of the mean over the spread, median | 0.15 % | 0.004 % | 0.9 % | 0.05 % |
| Error of the spread, median | 0.3 % | 0.02 % | 0.7 % | 0.04 % |
| Largest errors of a yield of 80 % | 35, 11, 5 % | 8, 2, 1 % | 77, 20, 12 % | 72, 20, 7 % |

These compare the same builds, so the noise of drawing them, 10 % of the
spread for the mean of 100, is not in them. The MTF is the mean of the two
directions averaged over the field, at the frequency where it is nearest 0.5.
The lenses where nothing helps have default tolerances larger than an air
space, or wavefronts of tens of waves, for which an MTF is fitted itself.

**Another metric** is not itself interpolated between the limits: within a
tolerance range an MTF or an RMS value bends, and errors that cancel in the
wavefront do not cancel in it. The lens is traced again at every limit,
refocused, and the same quadratic model is fitted to numbers that follow the
errors smoothly and give the metric exactly:

- MTF: the wavefront as a polynomial, the lateral colour, and the shift of the
  two pupils of Hopkins' overlap integral, which is worked out for each build
  with its own shift. Where a ray at the pupil's edge fails or the wavefront is
  too large to fit (tens of waves), the MTF itself, without cross terms;
- RMS spot and RMS wavefront: the errors of the rays;
- anything else: the value.

The first two get their cross terms from those of the wavefront. For a value
such as a focal length 8 random builds are traced, each with its mirror
image: the mean of the two holds products of two errors and no single ones.
Where they add more than 5 % of the spread, further builds with one error's
sign turned tell which errors take part, down to 2 % of the spread, and the
lens is traced with every pair of those. The products are kept if they
explain at least half of what was missing.

For every metric but the plain RMS wavefront, 20 of the builds are also traced and refocused
exactly. The result gives the difference, as an RMS and as a share of the
spread of the builds, and calls the estimate poor above a quarter of the
spread or when one of these builds has no value. VALIDATION.md has examples:
4 % of the spread for the worst field's MTF of a triplet.

**Yield** is the share of builds within the metric's limits, from the model
or, in `monte_carlo`, counted on traced builds with Wilson's 95 % interval.
A traced build that has no value (a blocked ray, an error in a target)
counts as one that fails. The mean, the spread and the percentiles are of
the builds with a value.

**Surface numbers.** Tilts and decenters insert rows into the traced lens,
but targets, and the code of Python targets, count surfaces as in the
prescription. What they read of a surface (radius, thickness, glass) has its
own errors; its tilt and decenter show only in rays, spots, wavefronts and
MTFs. Edge thicknesses are taken at the nominal lens's semi-diameters.

**Zoom positions** are toleranced together, all or some of them
(`configurations`), as one lens:

- An error is the same at every position: the same number of fringes over the
  surface's one clear aperture (that of the whole lens), the same change of
  an index, a thickness, a tilt or a decenter. The error of a space that zooms
  adds to its own length at each position. Solves and pickups are frozen at
  each position's own values.
- A compensator is by default **set once**: one amount for all positions,
  which minimises the mean square of the composite wavefront over them, by
  the weights of the configurations. A zoom lens is meant to hold its focus as
  it zooms, its back focus is adjusted when it is built, and the choice never
  promises more than the lens can do. With `per_position` it is set again at
  each position, as by an autofocus; each position then has exactly the
  results it has alone. One kind can be combined with the other.
- Each random build is drawn once and measured at every position. What the
  positions have in common stays in the statistics: the yield is the share of
  builds that pass at all of them, not the product of the separate yields. A
  build without a value at any position fails.
- As a whole the lens is as good as its worst position. Of a metric without a
  direction (a focal length without a limit) positions have different nominal
  values, so what counts is the largest departure from them.
- Each tolerance is listed with the position where it does most harm, and the
  inverse limits keep the budget at every position.

Where the focus is set once the positions are not at their own best focus, and
a small error of the focus would show in the result. The fast method therefore
starts from the exact common focus of the nominal lens. (For one position, and
for a focus at each, it starts from the prescription, as it always has: where
the nominal lens needs a large refocus, `check` can then call the estimate
poor.)

Runs that take long use several processes, with the same results bit for
bit. Checks: a defocused ideal lens, whose MTF and yield have a closed form;
the MTF of lenses with nine kinds of error against Optiland, within 1e-4;
sensitivities against the perturbed prescription evaluated directly
(`test_tolerance_metric`, `test_reference_tolerances`). For zoom positions
(`test_tolerancing_zoom`): two ideal lenses whose separation is in error,
where the focus error is the square of the second lens's magnification times
the error, and one correlated error makes the joint yield that of the worst
position; each position against a run on it alone, bit for bit; and a
five-times zoom against Optiland.

### Configurations (zoom)

A lens can have several configurations (zoom positions, focus settings,
alternate fields), as in Code V's zoom table: `configuration_names` and
`zoom` rows, each a parameter with one value per configuration. A row is a
surface parameter (any parameter of that surface: spacings, radii, tilts,
decenters, aspheric terms, model glass) or a system parameter (object
distance, object height, field angle, the aperture; an explicit field
table is scaled with the field). The surface table always holds
configuration 1. Every analysis runs on one configuration, with the clear
apertures of the whole lens: automatic semi-diameters pass the beam of
every configuration. Solves are recomputed in each configuration (an image
solve refocuses each zoom position).

The optimizer minimises the weighted sum of every configuration's merit.
Zoom rows flagged variable give one variable per configuration;
constraints hold in one configuration or in all of them. Tolerancing gives
all configurations, or some, the same errors in one run
([Tolerancing](#tolerancing)). Code V files carry the whole zoom table
(`ZOO` rows); Zemax files carry configuration 1 only.

Checked in `tests/test_configurations.py` against closed forms: a two-lens
zoom's EFL f1 f2 / (f1 + f2 - d) and BFL in every configuration, and the
optimizer recovering the spacings d = f1 + f2 - f1 f2 / F for target focal
lengths F.

### Optimization

`optics/lens_optimize.py` minimises the lens's merit function
(`LensData.merit`, see `optics/merit.py`) by damped least squares with the
lens's constraints held exactly, as Code V does. The merit's image term is
either the transverse ray errors at the image, from the chief ray or from
each spot's centroid, or the wavefront error in waves with piston and tilt
removed. Both are sampled with a Gaussian pupil of `rings` rings at every
field and wavelength, with the field and wavelength weights normalised so
the sum of squares is the weighted mean-square spot (m^2) or wavefront
(waves^2). Operands add weight x (value - target) for any property below.
The optimizer works as follows: each cycle solves the
KKT system of the damped normal equations and the linearised active
constraints (an active-set iteration, or a small QP solve where that
cycles), then takes a second-order correction step back onto curved
constraints. Steps are accepted on an exact-penalty merit; a final Newton
restoration meets the constraints to round-off. Radii vary as curvatures
(power, and so focal length, is nearly linear in them), and radius bounds
may not span a flat surface.

Constraints (held exactly) and operands (weighted in the merit) use the
same properties:
- first-order: EFL, BFL, working F-number, magnification, total track;
- thicknesses: the centre thickness after a surface, or the edge
  thickness after a surface, measured at the smaller of the two
  semi-diameters with the exact sag;
- at one field of the table: distortion (real over paraxial chief-ray
  height, at the paraxial focus; over f·θ for a largest field of 90° or
  more), chief-ray angle in image space, real
  image height, RMS spot (about the centroid) and RMS wavefront (piston and
  tilt removed), lateral colour;
- axial colour;
- the Seidel sums S-I to S-V;
- one real ray at any surface, the MTF at a frequency, and a Zernike term
  (next section);
- a function of your own ([below](#targets-written-in-python)).

`tests/test_merit.py` checks them against closed forms:
- a defocused perfect lens: RMS spot a / sqrt 2, RMS wavefront
  W020 / sqrt 12;
- an ideal lens: undeviated chief ray (image height f tan theta), and a
  telecentric stop at the front focal plane;
- colour from f(lambda) ∝ 1 / (n - 1);
- the Geiser triplet's published Seidel sums.

Optimizing reaches two closed-form designs. Minimising S-I alone reaches
Coddington's minimum-spherical bending q = 2(n^2 - 1)/(n + 2) within
1 %. A telecentricity constraint puts the stop at the front focal plane.

### Targets for rays, MTF and Zernike terms

`optics/targets.py` gives the value of any constraint or operand on one
state of a lens; the optimizer, the merit report and scripts all use it.
`target_value(target, lens, configuration)` evaluates a single one, and
`LensState(lens).value(target)` many on the same lens, sharing the rays and
wavefronts they need.

- **Rays.** One ray is chosen by its field, wavelength (the reference
  wavelength unless given) and the point where it crosses the aperture stop,
  `pupil_x` and `pupil_y`, as fractions of the stop's radius: (0, 0) is the
  chief ray. The ray is aimed at the real stop. At a surface, or at the image
  when none is given, in that surface's own coordinates (tilts included):
  - `ray_x`, `ray_y`, `ray_z`: where it meets the surface, from the vertex;
  - `ray_dir_x`, `ray_dir_y`, `ray_dir_z`: its direction cosines after the
    surface;
  - `ray_incidence`, `ray_refraction`: the angles between the surface normal
    and the ray before and after it, 0 to 90 degrees. At a mirror both are the
    angle of incidence.
- **MTF.** `mtf_tangential`, `mtf_sagittal` and `mtf_average` (the mean of the
  two) at a frequency in cycles/mm in the image: what the MTF analysis
  computes for the same field, by the same method, for all the wavelengths
  with their weights or for a single one.
- **Zernike.** `zernike` is the coefficient of one term, Z1 to Z37 in Noll's
  order and normalisation as in the Zernike analysis, in waves of its
  wavelength, with W = path(chief ray) - path(ray). The unit circle is the
  aperture stop. The fit is by least squares over the pupil's area at Gauss
  points; the analysis fits a square grid and approaches the same values as
  its grid is refined.

**Clear apertures.** As in Code V, only the stop limits the beam while
optimizing, so a target's value is that of the unvignetted pupil. Where a
clear aperture cuts the beam, the MTF panel shows the MTF of what passes and
the two differ; fields with vignetting factors are vignetted in both.

**Rays that fail.** A target has a value or raises an error that says what
failed; nothing stands in for a missing value. A ray target fails when its
ray misses a surface up to the one asked about, or is totally reflected
there; what happens after that surface does not matter. The optimizer refuses
a step to a lens on which a target has no value, and a starting lens that has
one. The MTF and Zernike terms are those of the part of the pupil that
passes, as in the analyses, and fail when nothing passes (Zernike also when
too few rays pass to fit all 37 terms). When only part of the pupil passes,
Zernike coefficients depend on how it is sampled and are a poor target. An
MTF target has a value even where the wavefront (hundreds of waves) is too
steep to resolve, which the MTF analysis reports as not resolved: it is then
near zero and good to a few hundredths only.

**Derivatives** are finite differences, as for every other property. Rays,
Zernike terms and the MTF are smooth in the lens parameters. The one
exception is the MTF where the OTF passes through zero: its modulus has a
corner there, and an optimizer holding an MTF near zero can stall. Aim for
frequencies where the design's MTF is well above zero.

**Cost.** An MTF traces the pupil densely enough to be exact at every
wavelength. On one processor thread it takes 0.05 to 0.15 s per field for
three corpus lenses of 6 to 18 surfaces and 0.5 s for the corpus's 19-surface aspheric
lens. Optimizing that lens takes 0.013 s per evaluation with the default merit,
0.023 s with four ray targets added, 0.022 s with four Zernike terms and 0.28 s
with four MTF targets on two fields, on a laptop with nothing else running
(`python -m tools.benchmark_optimize --targets`; TESTING.md has the
conditions). Bring the design close with the ray or wavefront merit first.

`tests/test_merit_targets.py` checks every kind against closed forms
(diffraction-limited and defocused MTF, a defocus Zernike term, the lens
equations of a ray), against the analyses, in zoom configurations, its
derivatives against central differences, and that optimizing on it reaches
its target. `tests/test_reference_targets.py` checks them against Optiland
(VALIDATION.md).

### Targets written in Python

A lens can carry Python functions (`LensData.python_targets`), used by
operands and constraints of kind `python`:

```python
def target(lens):
    """How uneven the spots are: the largest over the smallest."""
    spots = [lens.spot_rms(k) for k in range(lens.num_fields)]
    return max(spots) / min(spots)
```

`target` returns one number, in any unit you like: the operand's target or
the constraint's limits are in the same unit. `np` (NumPy) and `math` are
there, and other installed modules can be imported. In a zoom lens it is
called for each configuration. The code is executed afresh for every
evaluation, so it keeps nothing from one lens to the next.

`lens` is a read-only view of one configuration, as the optimizer sees it:
solves and pickups applied, only the stop limiting the beam. Lengths are in
m and angles in rad. Surfaces, fields, wavelengths and configurations count
from 0.

| Call | Value |
| --- | --- |
| `lens.value(kind, ...)` | Any built-in target with its settings, e.g. `lens.value("mtf_average", field=0, frequency=50)`: exactly the number the built-in target has |
| `lens.ray(field, pupil_x, pupil_y, surface, wavelength)` | One real ray, chosen as [above](#targets-for-rays-mtf-and-zernike-terms), with `x`, `y`, `z`, `dir_x`, `dir_y`, `dir_z`, `incidence`, `refraction` |
| `lens.spot_rms(field)`, `lens.wavefront_rms(field)` | RMS spot (m), RMS wavefront (waves) |
| `lens.efl`, `lens.bfl`, `lens.f_number`, `lens.first_order()` | Paraxial properties |
| `lens.get(surface, name)`, `lens.material(surface)`, `len(lens)` | The prescription |
| `lens.num_fields`, `lens.wavelengths`, `lens.configuration` | The field table's length, the wavelengths (m), the configuration's index |

**Consent.** The code runs in the optimizer's own process with all your
rights: it can read, change and delete files and use the network. **There is
no sandbox**, and the read-only view is not one: it prevents mistakes, not
malice. What protects you is that nothing runs until you have approved it.

- An approval is for the exact text. Any change needs a new one.
- It is kept in Kestrova's data folder on this computer (`approved_targets`,
  one file per approved text, tied to the computer's name), never in the
  project. A project, a lens file or the assistant cannot give one.
- Only the pages Kestrova serves on this computer can send an approval, and
  they do so when you click a button beside the code. A program that you run
  yourself, a script in the Script tab included, already has your rights and
  can approve code too.
- Code with invisible characters, or characters that reorder the text, cannot
  be approved: it would not run as it reads.
- `KESTROVA_DISABLE_SCRIPTING` turns Python targets off altogether.

An operand whose code is not approved is reported as **not run**, and the
total merit as unknown. Optimize, global search and the other searches stop
with a message instead of leaving the target out.

**Errors** name the target and the line. As with built-in targets, a function
that raises an error or does not return a finite number stops the
optimization if it does so on the starting lens; a later step to such a lens
is refused.

**Time.** An evaluation is stopped after 30 seconds, and the optimization with
it. It is stopped between two steps of Python code: a single long call into a
library runs to its end first, and code that catches every exception
(`except:` in a loop) can go on. Then close Kestrova. The optimizer
evaluates a target some hundreds of times, so keep functions fast. The
overhead of a target is about 2 ms per evaluation, plus what it computes.

**Derivatives** are finite differences, so the value should change smoothly
with the lens. `max` and `abs` have corners, where the optimizer can stall.

**Surface numbers** in the code are plain numbers. Inserting or deleting a
surface moves the operands' surfaces along, but cannot change the code.

`tests/test_python_targets.py` checks that a function repeats the built-in
targets to the last bit and optimizes to the same lens, a ray's axis crossing
at a spherical mirror against R (1 - 1 / (2 cos t)), limits, zoom, errors, and
every way that code might run without approval.

### Desensitizing and glass substitution

With the wavefront merit, `merit.desensitize` adds one residual per
tolerance: weight x sqrt(predicted increase of the compensated
mean-square wavefront at +-limit), from the fast tolerancing (default
tolerance set unless given). The merit then approximates nominal plus
as-built degradation, in the spirit of Code V's SAB. Two checks:
- the term equals the fast tolerancing's prediction;
- adding it never raises the predicted degradation and never lowers the
  nominal error (minimising f against f + g).

How much it helps depends on the lens. On the Geiser triplet with 4 mrad
element tilts and a 0.15 mm decenter, it cuts the predicted degradation
by about 3 % for 0.02 waves of nominal error, and the exact Monte Carlo
as-built mean is unchanged. That design was already close to as-built
optimal.

`optics/glass_expert.py` (Code V's glass expert) tries the nearest
catalogue glasses (0.01 in nd counts as 1 in Vd) on each glass, re-optimizes
with the lens's variables and keeps each substitution that lowers the
merit, in passes; model glasses are always replaced. Given N-F2 as the
flint of a thin achromat designed in closed form for N-BK7 / N-SF2, it
finds N-SF2.

### Global search

`optics/global_lens.py` looks beyond the nearest local minimum, in the
spirit of Code V's Global Synthesis. It runs the full constrained local
optimization from many starting points: the lens as given plus a
scrambled Sobol sequence over each variable's range. Radii are sampled as
curvatures, so a range can pass through flat. Default ranges:
- a curvature within max(2|c|, 0.5 / largest semi-diameter) of its value;
- a thickness from half to 1.5 times its value;
- any other parameter within max(|v|, its scale).

It returns the distinct designs that meet every constraint, best merit
first. Two results are the same design when every variable agrees to 1e-3
of its range. Starts can run in parallel processes (`workers`).
`tests/test_global_lens.py` checks it on a cemented achromat (focal length
and axial colour held), which has two zero-spherical bendings: local
optimization finds the nearer one, and the global search returns both,
matching the designs found by following the bending family.

A model glass, `MODEL:<nd>:<vd>`, has the dispersion
n = A + B/λ² + C/λ⁴ (λ in µm) fitted exactly to nd, to nF − nC = (nd − 1)/Vd
and to a partial dispersion on Schott's normal line,
P_g,F = 0.6438 − 0.001682 Vd (SCHOTT TIE-29), valid 0.38 to 1.0 µm. Its
nd and Vd can be variables; the optimizer keeps them inside the convex hull
of the vendor glasses' (nd, Vd) points. `snap_glasses` then replaces each
model glass by the nearest catalog glass, with 0.01 in nd counting as 1 in
Vd and SCHOTT inquiry glasses skipped; re-optimize after snapping.

## Physical Optics and Environment

### Polarization and coatings

`optics/polarization_trace.py` traces the 3x3 polarization ray-tracing
matrix (Chipman, Lam and Young) of every ray through the prescription. Each
surface contributes tau_s s s^T + tau_p p' p^T + k' k^T, as follows:
- **bare surface:** Fresnel coefficients;
- **coated surface:** the thin-film characteristic matrix of its coating
  (`LensSurface.coating`: layers in the order light meets them);
- **ideal mirror:** tau_s = -1, tau_p = +1;
- **ideal lenses and stops:** non-polarizing.

A parallel trace with non-polarizing interfaces removes the geometric
frame rotation. The result per ray is the polarization-averaged
transmittance, the diattenuation and the retardance; the pupil-averaged
transmittance comes per wavelength. `tests/test_polarization_trace.py`
checks:
- the Fresnel losses at normal and oblique incidence;
- a Brewster window;
- a quarter-wave MgF2 layer;
- a coated surface's retardance against the thin-film phases.

### Temperature and pressure

`optics/environment.py`: catalogue indices are relative to air at 20 C and
1 atm. At temperature T and pressure P:
- **indices:** each glass index becomes (n n_air,ref + dn_abs(T)) /
  n_air(T, P). The vendors' Schott dn/dT constants give dn_abs(T), and
  Edlen / Birch and Downs give the air index;
- **glass:** elements grow with their glass CTE (radii, aspheric terms,
  apertures, centre thickness);
- **air spaces:** grow with an optional housing CTE, and so do the
  decenters of surfaces (not those of coordinate breaks, nor the thicknesses
  written on them).

The traced system carries the environment, so every analysis can run at
temperature. `tests/test_environment_ghost_beam.py` checks:
- the air index (n - 1 = 2.718e-4 at 633 nm, 20 C, 1 atm);
- a thin singlet's f(T);
- vacuum;
- that a housing matched to the back focal length's thermal coefficient
  keeps focus.

### Ghosts

`optics/ghost_trace.py` traces every double reflection (i, j) of the
prescription with the exact tracer. Each ghost gets:
- the reflectances (Fresnel, or the coating) at the rays' angles;
- the ghost spot, its focus position and its irradiance relative to the
  image.

Checked on a plate in a converging beam: the ghost focuses 2t/n before the
image, with power R^2 (bare) or R_coat R_bare.

### Gaussian beams and image simulation

`optics/beam_lens.py` carries a beam's complex parameter q (with M^2)
through the prescription's exact paraxial ABCD matrix. It is checked
against Self's thin-lens waist formulas and against the thick-lens matrix
of `optics.physical.gaussian`. This is paraxial: no aberrations or
truncation.

The image simulator (`optics/imaging.py`) can use the wavelength-weighted
PSF of all the system's wavelengths (`polychromatic`).

## Layout, CAD and Drawings

### Element solids

`optics/io/cad_export.py` builds each glass element (one per glass, so a
cemented doublet gives two) and each mirror as a solid of revolution.
Its outline in the meridional half plane runs:

1. over the front surface from the axis to its clear aperture;
2. along a flat land to the outer diameter (the clear diameter plus
   `edge_margin`, 1 mm by default);
3. along a cylindrical edge;
4. back over the rear surface to the axis.

Past its clear aperture a surface continues as that flat land, the sag
at its semi-diameter, as on a real element. A mirror's substrate ends in
a flat back `mirror_thickness` (default D/8) behind its deepest point,
on the side the light leaves toward.

How each face is written:

- **Spheres:** exact (`SPHERICAL_SURFACE` in STEP; rational quadratic arcs
  in IGES).
- **Planes:** `PLANE`.
- **Conics, aspheres and Q surfaces:** surfaces of revolution of a cubic
  B-spline. It interpolates the sag by global interpolation (Piegl and
  Tiller, *The NURBS Book*, A9.1) with chord-length parameters. The
  number of points doubles until the curve matches the sag to 10 nm
  between them (`PROFILE_TOLERANCE`).
- **STEP (AP214):** each element is a `MANIFOLD_SOLID_BREP`. Revolved
  faces carry their seam edge (the profile from the rim to the pole) as
  CAD kernels expect.
- **IGES 5.3:** every face is a type 120 surface of revolution.

Units are millimetres. An element that is tilted or decentred as a whole, or
stands behind a fold mirror, is written where the rays meet it. Elements whose
two surfaces are tilted against each other, non-rotationally-symmetric
surfaces, and ideal lenses, are left out and listed.

The tests check these against closed forms, not against the exporter:

- element volumes against a cylinder plus two spherical segments,
  πs(3a² + s²)/6;
- that every STEP shell is closed;
- when OpenCascade is installed, that the files read back as valid
  solids whose volumes match the outline's (Pappus).

### Layout

`optics/lens_layout.py` returns the same outlines, sampled, and exact
rays per field:

- **2D:** the meridional fan.
- **3D:** the chief ray and the marginal ring.

Each ray is listed through every surface to the image plane.
Vignetted rays are dropped.

### ISO 10110 drawings

`optics/io/element_drawing.py` gives each glass element:

- the radius with its sense (CX/CC seen from outside the element), the
  clear aperture and the centre and edge thickness;
- 3/ power in fringes and 4/ centring in arc minutes, both from the
  tolerance set (DLF; TRX/TRY and the element tilts). 3/A(B/C) has the
  irregularity B from DFA and its rotationally symmetric part C from DFS. B is
  of the whole irregularity, so C is never more; with both, the drawing allows
  less than the analysis, where a surface has the two at once;
- nd and νd with their tolerances (DLN, DLV).

Codes the design does not determine (5/ surface imperfections, 0/ 1/ 2/
material imperfections, an irregularity without a tolerance) print as "—"
unless supplied.

## How the Engine Traces Rays

All analyses are built on one sequential engine (`backend/optics/raytrace.py`).

### Paraxial (first-order) trace

First-order properties come from a y-nu paraxial trace with signed indices
(a mirror reverses the direction of travel and the sign of the index):
EFL, BFL, FFL, principal planes, the paraxial image, the entrance and exit
pupils and the Lagrange invariant. The aperture stop is the `ApertureStop`
component, or otherwise the surface that limits the axial beam.

### Exact (real) ray trace

Spot diagrams, wavefronts, MTF, PSF, vignetting and relative illumination
use **exact 3D real rays**: vector Snell's law at every refracting surface,
exact intersection with spherical, conic and aspheric surfaces, and rays
aimed iteratively so that pupil coordinates map onto the real stop.
No small-angle approximation is made in these analyses.

### Speed

A compiled kernel (`optics/_fasttrace.py`, Numba) traces every surface
type of the lens data editor, refracting or reflecting and in any frame.
It performs the same operations as the NumPy trace, ray by ray, and runs
the Newton iteration that aims rays at the stop around the same loop.
Small batches run serially and large ones (rays times surfaces of 1,500
or more) in parallel, with identical results. The transverse merit aims
and traces all the fields of a wavelength in one batch. Without Numba, or
with `OPTICS_NO_NUMBA=1`, everything uses NumPy and gives the same results
to round-off.

The Huygens sum has a kernel of its own (`optics/_fastwaves.py`). Along a row of
the image the phase of a wavelet is stepped by complex products, from three
exact values in every run of points. Each row is summed by one thread, so the
result does not depend on their number. Rays are traced and wavelets added in
blocks, which keeps the memory at about a hundred megabytes at most.

Surface slopes are analytic for every type:

- **Q aspheres:** the departure is the polynomial D(x) = sum a_m Q_m(x),
  x = (r/R)^2, evaluated with its derivative by Horner's rule.
- **Zernike surfaces:** held as the equivalent XY polynomial. The
  expansion is exact: rho^|m| cos(m theta) and rho^|m| sin(|m| theta) are
  the real and imaginary parts of (u + iv)^|m|.
- **Toroids:** the derivative of the swept conic in closed form.

`tests/test_fasttrace.py` checks the kernel against the NumPy trace to
round-off on each surface type. It checks the slopes against
extrapolated differences of the sag, the Q sag against the Jacobi and
Forbes-basis evaluation, and the Zernike monomials against the
polynomials.

### Ideal (thin) lenses

A `ThinLens` is an *ideal paraxial lens*, like Zemax's paraxial surface:
it maps ray direction tangents as t' = t - (x, y)/f, which images every
pair of conjugate planes without aberration. It therefore shows first-order
behaviour and chromatic effects only (its focal length scales with
wavelength as (n_ref - 1)/(n(lambda) - 1) of its glass, with f defined at
the analysis reference wavelength). Use `ThickLens`, surfaces and mirrors
to see real aberrations.

## Single Surface Refraction

### Surface power

```
Φ = (n2 - n1) / R
```

R is positive if the centre of curvature is to the right of the surface.

### Imaging by one surface (same sign convention as above, s < 0 to the left)

```
n2/s' - n1/s = (n2 - n1) / R
```

### Lensmaker's equation (thick lens in air)

```
1/f = (n - 1) * [1/R1 - 1/R2 + (n-1)*t / (n * R1 * R2)]
BFL = f * (1 - (n - 1) * t / (n * R1))
```

## Fields and Wavelengths

A system may carry a Code V style field table: points in x and y as object
heights, field angles (the next section) or paraxial image heights, each
with a weight and vignetting factors VUX, VLX, VUY, VLY that limit its pupil
to -(1 - VL) .. (1 - VU). Wavelengths may be weighted. Without a table the
fields are 0, 0.7 and 1 of the largest field along y.
Field analyses and the optimizer's ray-error merit use the table and the
weights; off-axis tangential MTF is taken along each field's image
direction.

RMS spot sizes integrate over the pupil area by Gaussian quadrature
(G. W. Forbes, JOSA A 5, 1943, 1988): ring radii at Gauss-Legendre nodes
in r^2, each ray weighted by its share of the pupil area.

### Field angles, also of 90 degrees and more

For an object at infinity a field is the direction its light travels in. A
field table states it in one of two ways, both in radians (θ is the angle to
the axis; at 0 the light travels along +z):

- **`angle`**: x and y are the angles whose tangents are the direction's
  tangents, d ∝ (tan x, tan y, 1). With both set neither can reach 90°, since
  the tangents end there; such a point is refused with a message that names
  the other type. With only one of them set it is the angle to the axis
  itself, and can be anything below 180°.
- **`polar_angle`**: θ = √(x² + y²), towards (x, y):
  d = (sin θ · x/θ, sin θ · y/θ, cos θ). It states every direction below 180°.

On the x and y axes the two are the same. The largest field of a lens
(`field_angle`) is an angle to the axis. From 90° the light comes from the
side or from behind and still travels to the lens's front, as in a fisheye.
`optics/field_angles.py` holds these definitions.

**What changes at 90°.** A paraxial chief ray has the slope tan θ, which has
no meaning from 90° on. So when the largest field of a lens is 90° or more:

- a **relative field** (0.7 of the field, the steps of a field curve) is that
  fraction of the *angle*. For a smaller largest field it is that fraction of
  tan θ, as it always was;
- a field table whose largest field is zoomed keeps its relative fields, so
  one that is zoomed to or from 90° or more is scaled by the angle;
- the **ideal image** is f·θ, not f·tan θ, wherever distortion or an ideal
  image height is given: the distortion curve and grid, the field summary, the
  merit target. Results name it (`distortion_reference`: "paraxial" or
  "f_theta");
- first-order quantities that are proportional to the field take θ in radians
  in place of tan θ: the chief ray's slope and with it chief-ray solves, the
  Lagrange invariant and the Seidel sums S-II to S-V. Third-order theory does
  not describe such a field; the sums stay finite and comparable between
  versions of one lens, no more.

Real rays do not depend on this choice: a field of 60° has the same rays,
spots, MTF and wavefront in a table that ends at 60° and in one that ends at
92.5°. Its distortion is another number, because it is against another ideal.

**Rays.** A beam starts on a plane square to its direction, in front of the
whole lens as the light sees it. Its two axes come from x and y by the least
turn that brings z to the beam's direction, so nothing jumps at 90°. Aiming
at the stop is the same search as for other fields.

**Which point of a surface.** A line meets a sphere twice. A ray more or less
along the axis takes the point next to where it crosses the vertex plane. One
that travels across the axis (its cosine to the axis below 0.01, or any ray
that started from 90° or more) has no such guide: it takes the point where it
passes the surface in the sense in which the light travels there, from the
side the light comes from to the other, on the vertex's half of the surface.
A ray at 90° or more never meets a plane that is square to the axis: such a
lens needs a front surface that curves towards the light. Rays that are
reflected steeply inside a lens follow the same rule in the ghost analysis.

**Files.** `.seq` and `.zmx` files hold field angles as x and y. A field of
90° or more is written as it is, with a warning, since another program may not
take it. A `polar_angle` field is written as the x and y of the same
direction; one that they cannot state is left out, and a warning names it.

`tests/test_wide_fields.py` and `tests/test_reference_wide.py` check this
against closed forms, ray-optics and Optiland.

## Aberrations and Image Quality

- **Seidel (third-order) sums** S1 to S5, CL and CT follow Welford,
  *Aberrations of Optical Systems*. Wavefront coefficients are
  W040 = S1/8, W131 = S2/2, W222 = S3/2, W220 = (S3 + S4)/4, W311 = S5/2.
  Real-ray measures are reported alongside for comparison.
- **OPD** is W = OPL(chief) - OPL(ray) on a reference sphere centred on
  the chief ray's image point and passing through the exit pupil (a plane
  wave for an image at infinity).
- **RMS wavefront error** has piston and tilt removed (tilt only moves the
  image), in the analyses, the merit function and tolerancing alike. It and
  the Strehl ratio are integrated by Gaussian quadrature over the pupil.
- **PSF and MTF** come from the pupil function built from the real-ray
  OPD. The Strehl ratio is |int P|^2 / (int |P|)^2 over the pupil: the
  intensity at the chief ray's image point relative to a perfect lens.
- **Diffraction limited** means Strehl >= 0.8 (Maréchal criterion,
  about lambda/14 RMS wavefront error).
- **Relative illumination** is the projected solid angle of the real ray
  bundle at each field point relative to the axis (it includes cos^4
  obliquity, pupil aberrations and vignetting).

## Materials

Glass data comes from the vendors' own catalog files: SCHOTT, OHARA, HOYA
and CDGM (820 glasses; see `backend/tools/build_glass_catalog.py`).
Crystals, IR materials, polymers and water use published dispersion
formulas, each with its citation in `backend/optics/materials.py`.
Every index comes from the dispersion formula and is refused outside the
wavelength range the source states. Properties a source does not give are
left empty rather than estimated.

### User glasses

A glass from a private catalog (`PRV` in a `.seq` file) or an imported AGF
catalog becomes a material name that holds its data, as a model glass's
does: `GLASS:<name>:AGF<formula>:<coefficients>:<range>[:<properties>]` or
`GLASS:<name>:TABLE:<um>=<n>,...:`. A design therefore opens with the same
indices on any computer, and does not change when a catalog does.

- **AGF catalogs** (`backend/optics/io/agf.py`): all 13 dispersion formulas,
  the wavelength range, CTE, density and the dn/dT constants about the
  catalog's own temperature. A glass that lacks coefficients its formula
  needs is left out and named, never completed with zeros. If the formula
  and the catalog's stated nd differ by more than 1e-4, the import says so.
  Transmittance is not read.
- **Index tables:** exact at their own wavelengths. Between them the index is
  a cubic spline in Buchdahl's chromatic coordinate (in wavelength for
  tables wholly beyond 1 µm). Through the F, d and C lines alone the error
  between them is 5e-6 for the median glass of the built-in catalog and
  1.4e-4 for the worst. A table is refused more than 1 nm outside its ends.
- **Names:** a built-in glass wins over a user glass of the same name;
  `NAME_CATALOG` means the user's.
- **Limits:** a `.seq` file holds indices at one list of wavelengths, so a
  formula glass is written at the lens's wavelengths, with a warning. A
  `.zmx` file holds only the name. Glass substitution and snapping choose
  from the built-in catalogs.

Reference wavelengths: d line 587.56 nm (helium), e line 546.07 nm
(mercury), F line 486.13 nm, C line 656.27 nm.

## Ray Types

- **Chief ray**: from the edge of the field through the centre of the aperture stop.
- **Marginal ray**: from the axial object point through the edge of the aperture stop.
- **Fill rays**: a grid of rays across the pupil.

## Key Assumptions and Limits

1. Sequential tracing: each ray meets the surfaces in a fixed order.
   Non-sequential tracing is out of scope (ROADMAP.md); the prototype
   was archived at the git tag `archive/non-sequential`.
2. Ideal thin lenses are aberration-free by construction (see above).
3. Polychromatic analyses sample the wavelengths you list.
4. Coatings and polarization are traced through the prescription for
   transmittance, diattenuation, retardance and ghosts. The MTF and PSF
   use the scalar wavefront (amplitude apodization from coatings and
   polarization is not included). Scattered light is not traced; BRDF
   models and their total integrated scatter are in `optics/radiometry`.
5. First-order values (EFL, BFL, pupils, solves) are computed at the
   reference wavelength, `analysis_settings.wavelength`, which defaults to
   550 nm and is independent of the order of `wavelengths`.
