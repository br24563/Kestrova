# API Reference

## Base URL

```
http://localhost:8000/api
```

The desktop app's engine listens on a free port on 127.0.0.1 instead. The
running server documents every endpoint interactively at `/docs` (Swagger
UI) and `/openapi.json`. All lengths are metres and angles radians unless
a field's name says otherwise (`..._mm`, `..._deg`).

Many endpoints take a `system`. That is the engine's internal form of a
lens: get it from `POST /api/lens/resolve` and pass it on as it is. Its
contents are not part of the public API and can change; describe lenses with
`lens` (lens data).

## Endpoints

### System

#### GET /api/system/default

Returns the default two-lens optical system.

**Response:**
```json
{
  "system": { ... },
  "warnings": []
}
```

#### GET /api/health

Health check endpoint.

**Response:**
```json
{
  "status": "healthy",
  "version": "0.7.1",
  "features": {
    "ray_tracing": true,
    "analysis": true,
    ...
  }
}
```

### Fields and wavelength weights

Any `system` (and any `lens`) may carry a field table and wavelength
weights; without them results are unchanged.

```json
{
  "fields": [ { "x": 0, "y": 0 },
              { "x": 0, "y": 0.0698, "weight": 2, "vuy": 0.2, "vly": 0.1 } ],
  "field_type": "angle",
  "wavelength_weights": [1, 2, 1]
}
```

`field_type` is `object_height` (m, finite object), `angle` (rad, object
at infinity; direction tangents tan x, tan y), `polar_angle` (rad, object at
infinity; √(x² + y²) off axis, towards (x, y)) or `paraxial_image_height`
(m). Angles go to below 180 degrees; an `angle` point with both x and y ends
at 90, a `polar_angle` one does not
([OPTICS.md](OPTICS.md#field-angles-also-of-90-degrees-and-more)). A field
that cannot be stated is a 400 with the reason. null picks angle or object height from the object distance. The
vignetting factors `vux`, `vlx`, `vuy`, `vly` limit the pupil to
-(1 - vl) .. (1 - vu) as in Code V. Without a table the fields are 0, 0.7
and 1 of the object height along y.

#### POST /api/analyze/fields

`{ "system", "rings": 8 }` → per field: real chief ray and paraxial image
position, distortion, wavelength-weighted RMS spot and centroid (pupil
integrated by Gaussian quadrature), each wavelength's RMS and the vignetted
fraction; plus `weighted_rms_spot` = sqrt(sum w rms^2 / sum w) and
`distortion_reference`: "paraxial", or "f_theta" for a largest field of 90
degrees or more, whose ideal image is f·θ.

#### POST /api/analyze/mtf, /through-focus-mtf, /mtf-vs-field

Wavelength-weighted diffraction MTF over the field table, by `method`
"fft" (pupil autocorrelation), "hopkins" (direct integration of the pupil
overlap; matches the diffraction-limited closed form to round-off, but is
slow where surfaces block rays) or "auto" (default: Hopkins, or the FFT
where surfaces block rays). Results give the `method` that ran, and
`resolved`: false when the wavefront is too steep for it. `/mtf` gives tangential, sagittal and diffraction-limit
curves for a `field`; `/through-focus-mtf` the MTF at `frequency_mm` against
image-plane shift (default scan finds the peak, flags `peak_at_scan_edge`);
`/mtf-vs-field` the MTF at `frequencies_mm` from axis to edge.

#### POST /api/analyze/psf

`{ "system", "field": 0, "grid": 64, "image_size": 65, "extent_airy": null }`
→ the wavelength-weighted diffraction PSF of a field-table entry (peak 1)
about the reference chief ray, with `encircled` and `ensquared` energy
against `radius_mm`, the `diffraction_limited_encircled` energy
(1 − J0² − J1²), `radius_80_mm`, `airy_radius_mm` and the Strehl ratio per
wavelength. The view fits the energy unless `extent_airy` is given.
`exceeds_window` is true when the blur is wider than the diffraction
calculation's window: the image is aberration-limited and the spot diagram
describes it.

#### POST /api/analyze/field-plots

`{ "system", "points": 11 }` → against field: `distortion` (relative to the
paraxial image height, or as `distortion_reference` says: "f_theta" for a
largest field of 90 degrees or more), `ftheta_distortion` (object at infinity:
(y − fθ)/fθ), `lateral_colour_mm` (chief-ray offset of each wavelength from
the reference, real rays) and `relative_illumination` with `cos4`.

#### POST /api/analyze/huygens-mtf

`{ "system", "field": 0, "frequencies_mm": null, "image_radius_mm": null }` →
the wavelength-weighted MTF from the Huygens sum on the image surface:
`frequency_cyc_per_mm` (measured in that surface), `tangential`, `sagittal`,
`diffraction_limit` and `cutoff_cyc_per_mm` as from `/api/analyze/mtf`.
`error` estimates the largest error of the curves, and `resolved` is false where
it is over 0.005. `warnings` says in words what limits the result.
`pupil_method` is null or `{ "method", "resolved", "largest_difference" }`: how
far the MTF of `/api/analyze/mtf` lies from this one. `incidence_deg` is the
chief ray's angle to the image surface's normal, `exit_pupil_distance_mm` null
for a telecentric lens, `pupil_passed` the share of the pupil whose rays arrive;
`rays`, `rings`, `grid_points`, `grid_pitch_mm` and `light_beyond_grid` say how
it was sampled. `image_radius_mm` curves the image surface. An image too wide
for the sum, an afocal lens or a field without light is a 400 with the reason.

#### POST /api/analyze/huygens-psf

`{ "system", "field": 0, "image_size": 65, "half_width_mm": null,
"image_radius_mm": null }` → the same keys as `/api/analyze/psf` (but
`energy_total` and `exceeds_window`) from the Huygens sum, with `peak_strehl`
(the highest value in the view against that of the same rays in step), `error`
(as a share of the peak), `resolved`, `warnings` and the sampling as above. A
`strehl` is null where that wavelength's chief ray cannot be traced.

#### POST /api/analyze/line-spread

`{ "system", "field": 0, "points": null, "half_width_mm": null,
"method": "auto" }` → the wavelength-weighted line spread of a field-table
entry: `position_mm` from the reference chief ray, `tangential`,
`sagittal` and `diffraction_limit` (1/mm, unit area), `edge` (the edge
spreads by direction), `fwhm_mm` (null where the view cuts it),
`peak_ratio` (against the diffraction limit), `cutoff_cyc_per_mm`,
`method` and `resolved`. The Fourier transform of a line spread is the OTF
of `/api/analyze/mtf`. `resolved` is false where the aberrations are too
large for diffraction; `method` is then "geometric", the spread of rays. A
`half_width_mm` too wide for the diffraction calculation is a 400.

#### POST /api/analyze/distortion-grid

`{ "system", "points": 11, "reference": "paraxial" | "f_theta",
"wavelength": null }` → `ideal_mm` and `real_mm`, the ideal and real
chief-ray image points of `points` × `points` field points, row by row
from the lower left, in the reference paraxial image plane (null where the
chief ray cannot be traced); `distortion` per point, `blocked`,
`max_distortion` (signed) with `max_distortion_at_mm`,
`max_displacement_mm`, `max_relative_displacement`, `failed_count` and
`blocked_count`. "f_theta" needs an object at infinity, and is what a largest
field of 90 degrees or more gets with either; `reference` in the reply says so.

#### POST /api/analyze/field-mtf

`{ "system", "field": 1, "frequencies": [10, 20, 40], "grid": 64 }` →
wavelength-weighted diffraction MTF of one field, tangential along the
field's image direction and sagittal across it (cycles/mm).

### Lens Data (surface-by-surface prescription)

A `lens` is a Code V / Zemax style surface table. Each surface has
`radius` (0 = flat), `thickness` to the next surface, `conic`,
`aspheric_coefficients` (A4, A6, ...), `material` after it (null = air,
`"MIRROR"` reflects), `semi_diameter` (null = automatic from real rays) and
`is_stop` (exactly one surface). Per surface, `variables` lists parameters
the optimizer may change, `solves` maps `thickness` or `radius` to a solve,
and `pickups` maps a parameter to `{source, parameter, scale, offset}`.
Lens-level fields: `object_distance` (null = infinity), `object_height` or
`field_angle` (rad), optional `entrance_pupil_diameter`, `wavelengths`.

Solve kinds: `marginal_height` / `chief_height` (thickness; target height
at the next surface, 0 = paraxial image), `marginal_angle` / `chief_angle`
(radius; target slope after the surface) and `f_number` (radius; working
F-number).

#### POST /api/lens/from-system

`{ "system": {...} }` → `{ "lens": {...} }`, the prescription of a
component-based system (round trip is exact).

#### POST /api/lens/resolve

`{ "lens": {...}, "configuration": 0 }` → `{ "lens", "system",
"first_order", "configuration" }`: pickups and solves applied, automatic
semi-diameters filled, the component-based `system` for every other
analysis endpoint, and EFL, BFL, F-numbers, NAs, image position and pupils.
`first_order.ideal_image` says what the paraxial image height is: "paraxial",
or "f_theta" for a largest field of 90 degrees or more. For
a multi-configuration lens, `system` and `first_order` are those of
`configuration` (0-based); `/api/lens/optimize` and the tolerancing
endpoints take the same field.

#### POST /api/lens/global-optimize

`{ "lens", "starts": 16, "max_evaluations": 200, "bounds": {}, "ranges":
{}, "seed": 0, "keep": 5, "workers": 1 }` → `{ "solutions": [{ "lens",
"merit", "variables", "start", "first_order" }], "starts", "feasible",
"distinct", "evaluations" }`. Local optimizations run from the lens as
given (`start` 0) and from `starts` Sobol points over the variables'
ranges. The response holds the distinct designs that meet every
constraint, best merit first. `bounds` limit every local optimization (as
for `/api/lens/optimize`); `ranges` set where starts are drawn (radii as
curvatures in 1/m).

#### POST /api/lens/substitute-glasses

`{ "lens", "surfaces": null, "candidates": 8, "vendors": null,
"include_inquiry": false, "max_evaluations": 150, "passes": 2 }` → `{
"lens", "system", "first_order", "merit_before", "merit_after",
"substitutions": [{ "surface", "from", "to", "merit" }], "evaluations" }`:
the glass expert.

A desensitizing term is set on the lens (`merit.desensitize`: `weight`,
`tolerances` as for `/api/lens/tolerance`, `rings`; wavefront merit
only). `/api/lens/merit` reports it per tolerance.

#### POST /api/analyze/polarization

`{ "system", "field": 0, "wavelength": null, "grid": 21 }` → pupil maps of
`transmittance`, `diattenuation` and `retardance` (rad; null outside the
pupil) and `summary` (pupil-averaged transmittance per wavelength and
weighted). Lens surfaces take a `coating`: `{ "name", "layers": [{
"material" | "n", "k", "thickness" (m) }] }`, layers in the order light
meets them.

#### POST /api/lens/environment

`{ "lens", "temperatures": [..], "pressure": 101325, "mount_cte": null,
"configuration": 0, "system_at": null }` → `{ "rows": [{ "temperature",
"pressure", "efl", "bfl", "focus_shift", "rms_wavefront",
"depth_of_focus" }], "system"? }`. `focus_shift` is the paraxial focus
minus the image plane. Systems carry `environment: { "temperature",
"pressure" }`.

#### POST /api/analyze/ghost-trace

`{ "system", "field": 0, "wavelength": null, "rings": 6, "top": null }`
→ `{ "ghosts": [{ "surfaces", "fraction", "power", "rms_radius",
"centroid", "focus_shift", "relative_irradiance" }], "image_rms_radius" }`,
brightest first.

#### POST /api/analyze/gaussian-beam

`{ "system", "waist_radius", "waist_distance": 0, "wavelength": null,
"m2": 1 }` → output waist radius and position (from the image plane),
Rayleigh range, divergence, beam radius at the image plane and along the
axis. `/api/analyze/imaging` also takes `polychromatic`.

#### POST /api/lens/layout

`{ "lens", "configuration": 0, "rays": 7, "pupil": "fan" | "ring",
"wavelength": null }` → `{ "elements": [{ "name", "outline": [[z, r],
...] }], "rays": [{ "field", "pupil": [px, py], "points": [[x, y, z],
...] }], "fields", "stop": { "z", "semi_diameter" }, "image": { "z",
"half_height" }, "warnings" }`: element outlines (meridional section, m)
and exact rays through every surface. An element, the stop or the image that
is tilted or off the z axis also has `"frame": { "origin": [x, y, z],
"rotation": [[...], [...], [...]] }`: a point p of the element is at
origin + rotation p. `/api/lens/export` also takes
`"format": "step" | "igs"` (with `edge_margin`, default 0.001 m, and
`mirror_thickness`, default D/8): the elements as STEP AP214 solids or
IGES surfaces of revolution, in mm.

#### POST /api/lens/footprint

`{ "lens", "surface", "configuration": 0, "fields": null, "wavelengths":
null, "rings": 6 }` → where the beams meet a surface (`surface` = the
number of surfaces is the image), in m in the surface's coordinates.
`clear_aperture` has its `shape`, `semi_diameter`, `half_x`, `half_y`,
`obscuration` and whether it is `automatic`; `max_radius` is the farthest
ray. Each of `beams` (one per field and wavelength) has `x` and `y` per
ray (null where it does not arrive), `status` (`passed`, `blocked_here`,
`blocked_before`, `blocked_after`, `failed_before`, `failed_after`), the
`outline`, the `chief`, `max_radius`, `arrived_fraction` and
`passed_fraction` of the pupil, and `lost`: `{ "surface", "reason":
"aperture" | "fails", "rays" }`, with `surface` null for rays that cannot
be aimed. By default all fields at the reference wavelength. A coordinate
break has no footprint (400).

#### POST /api/lens/report

`{ "lens", "configuration": 0, "title": null, "author": "", "mtf": true,
"plots": true, "tolerances": true, "trials": 2000, "drawings": true }` → `{ "html" }`:
the design report as one self-contained HTML page (inline CSS and SVG),
laid out for printing to PDF.

#### POST /api/lens/drawings

`{ "lens", "configuration": 0, "tolerances": null, "edge_margin": 0.001,
"notes": {} }` → `{ "drawings": [{ "name", "surfaces", "glass",
"center_thickness", "edge_thickness", "clear_diameter", "outer_diameter",
"left", "material", "right", "svg", "html" }] }`: ISO 10110 data per
glass element. `left`/`material`/`right` are (label, value) rows; `notes`
fills the codes the design does not set (`"0/"`, `"1/"`, `"2/"`, `"5/"`,
`"irregularity"` of surfaces without a `DFA` tolerance).

#### POST /api/script/run

`{ "code", "lens": null, "timeout": 120 }` → `{ "output", "error",
"lens", "duration", "timed_out" }`: runs Python with the scripting API
(`ks`, `np`, `lens`) in its own process (see SCRIPTING.md). Refused (403)
unless the client, the Host header and any Origin are this computer's
loopback, or when `KESTROVA_DISABLE_SCRIPTING` is set.

#### GET /api/script/reference

→ `{ "reference": [{ "name", "signature", "doc" }] }`: the scripting API.

#### POST /api/lens/merit

`{ "lens" }` → `{ "configurations": [{ "configuration", "image_kind",
"image_rms", "image_contribution", "operands": [{..., "value",
"contribution", "index"}], "merit" }], "merit" }`: the lens's merit
function (`lens.merit`) term by term. `image_rms` is the RMS spot (m) or
RMS wavefront (waves). `/api/lens/optimize` returns `merit_report_before`
and `merit_report`, and its `rms_spot_before` / `rms_spot_after` are the
image term of the requested configuration. An operand whose Python code is
not approved has `value` and `contribution` null and the reason in `not_run`;
the merits that would include it are null.

#### POST /api/python-targets/status, /approve, /withdraw

`status`: `{ "targets": [{"name", "code"}] }` → `{ "targets": [{"name",
"approved", "problem"}] }`: whether the user has approved each code on this
computer, and why one cannot be approved (`problem`, else null). Runs nothing.

`approve` and `withdraw`: `{"name", "code"}` → `{"name", "approved",
"problem"}`. `approve` lets exactly this code run on this computer, with all
the user's rights ([OPTICS.md](OPTICS.md#targets-written-in-python)). It
belongs behind a user's click beside the code. It checks the syntax (400 with
the line) and runs nothing. Both are refused (403) under the same conditions
as `/api/script/run`.

#### POST /api/lens/configurations

`{ "lens" }` → `{ "configurations": [{ "configuration", "name",
"first_order" }] }`: first-order data of every configuration.

```json
{
  "lens": {
    "surfaces": [
      { "label": "STO", "is_stop": true, "semi_diameter": 0.008, "thickness": 0.002 },
      { "element": "L1", "radius": 0.05, "thickness": 0.006, "material": "N-BK7",
        "variables": ["radius"] },
      { "element": "L1", "radius": -0.08, "thickness": 0.1,
        "solves": { "radius": { "kind": "f_number", "target": 4 },
                    "thickness": { "kind": "marginal_height" } } }
    ],
    "object_distance": null,
    "field_angle": 0.0873
  }
}
```

#### POST /api/lens/optimize

`{ "lens", "bounds": {"1.radius": [0.02, 1.0]}, "max_evaluations": 300 }`
→ constrained damped least squares over the variables, minimising the
transverse ray errors over fields 0, 0.7 and 1 and all wavelengths with
solves, pickups and the lens's `constraints` held. Radius bounds must not
span a flat surface (radii vary as curvatures). Returns the optimized `lens`
and `system`, `variables`, `rms_spot_before` / `rms_spot_after` (m),
`first_order`, `constraints` (each with its `value` and `satisfied`),
`history` (merit, violation and damping per cycle), `iterations`,
`evaluations`, `success` (all constraints met) and `message`. As in Code V,
only the stop limits the beam while optimizing.

Constraints are part of the lens:

```json
"constraints": [
  {"kind": "efl", "target": 0.1},
  {"kind": "edge_thickness", "surface": 1, "minimum": 0.0015},
  {"kind": "center_thickness", "surface": 2, "minimum": 0.002, "maximum": 0.006}
]
```

Kinds: `efl`, `bfl`, `working_f_number`, `magnification`, `total_track`,
and per surface `center_thickness` and `edge_thickness` (m). Give a
`target`, or a `minimum` and/or `maximum`.

One real ray: `ray_x`, `ray_y`, `ray_z` (m), `ray_dir_x`, `ray_dir_y`,
`ray_dir_z` (direction cosines), `ray_incidence`, `ray_refraction` (rad),
with `surface` (null: the image), `field` (null: the last), `wavelength` (an
index into `wavelengths`; null: the reference wavelength), `pupil_x` and
`pupil_y` (fractions of the stop's radius; null: 0). The MTF:
`mtf_tangential`, `mtf_sagittal`, `mtf_average`, with `frequency`
(cycles/mm), `field` and `wavelength` (null: all of them, weighted). A
Zernike coefficient: `zernike` (waves), with `term` (Noll's index, 1 to 37),
`field` and `wavelength`. A setting that a kind does not take is refused.
[OPTICS.md](OPTICS.md#targets-for-rays-mtf-and-zernike-terms) defines them.
The operands of `lens.merit` take the same kinds and settings, with a
`target` and a `weight`:

```json
"merit": {"operands": [
  {"kind": "ray_incidence", "surface": 3, "pupil_y": 1.0, "target": 0.3, "weight": 0.01},
  {"kind": "mtf_average", "field": 1, "frequency": 50, "target": 0.6, "weight": 0.001}
]}
```

A function of the lens's own: `python`, with `function`, the name of one of
its `python_targets` (`[{"name", "code"}]`, code that defines
`target(lens)`). If its code is not approved on this computer, or runs for
more than 30 seconds, the request is a 403 that names it.

If a target has no value on the starting lens, for example because its ray
misses a surface, the request is a 400 that names the target and says why.

A surface whose `material` is a model glass, `"MODEL:<nd>:<vd>"`, may list
`glass_nd` and `glass_vd` among its `variables`; they stay inside the
catalog glass map. It may also be a glass of the user's imported catalogs
(below), by name; the lens then stores its self-contained
`"GLASS:<name>:..."` form.

#### POST /api/lens/tolerance

Fast tolerancing in the manner of Code V's TOR.

`{ "lens", "tolerances": [...], "compensators": [...], "trials": 20000,
"rings": 6, "seed": 0, "rss_budget": 0.05, "metric": {...}, "check": null,
"configuration": 0, "configurations": null, "whole_field": null }`

`metric` is what is measured. Default: the RMS wavefront error over the
whole field, `{"kind": "wavefront_rms", "over_fields": "average"}`. It takes
the settings of a merit target (`kind`, `field`, `frequency`, `surface`, ...),
with `configuration` only to measure one of several configurations, and:

- `over_fields`: `"average"` (by the field weights; RMS values as a root mean
  square) or `"worst"`, instead of `field`;
- `minimum`, `maximum`: a build passes within them (SI units).

Example: `{"kind": "mtf_average", "frequency": 50, "over_fields": "worst",
"minimum": 0.3}`. `check` is how many builds are traced exactly to compare
the estimate with (default 20; 0 for the default metric without limits).

Tolerances use Code V's names:

| Kind | Meaning |
|---|---|
| `DLF` | Radius error in fringes at `test_wavelength` over `test_diameter` |
| `DLR` | Radius error (m) |
| `DLT` | Thickness error (m) |
| `DLN`, `DLV` | Index and Abbe-number errors of the glass after the surface |
| `DSX`, `DSY` | Surface decenter (m) |
| `TRX`, `TRY` | Surface tilt (rad) |
| `DLX`, `DLY` | Element decenter (m), over `surface`..`last_surface` |
| `BTX`, `BTY` | Element tilt (rad), over `surface`..`last_surface` |
| `DFA` | Astigmatic irregularity, in fringes peak to valley at `test_wavelength` over `test_diameter` |
| `DFS` | Rotationally symmetric irregularity, in the same fringes |

Each tolerance takes a `limit` (±) and a `distribution`: `uniform`,
`gaussian` (σ = limit/2, truncated at the limit) or `end_point`. Without
`tolerances`, the starting set from `/api/lens/tolerance/defaults` is used.
A `DFA` lies along a random direction in every build, unless it has an
`orientation` (rad, from x toward y, where a positive error is highest). The
shapes are in [OPTICS.md](OPTICS.md#tolerancing).

Compensators minimise the RMS wavefront error over the field, whatever the
metric, all together:

| Kind | Adjusts |
|---|---|
| `back_focus` | the thickness to the image (m); the default, alone |
| `thickness` | the thickness after `surface` (m) |
| `decenter` | `surface`..`last_surface` sideways (m) |
| `tilt` | `surface`..`last_surface` about the first vertex (rad) |
| `image_tilt` | the image plane about its vertex (rad) |

Each takes an optional `limit` (±). The last three act along or about both x and
y, each within the limit, unless `axis` is `"x"` or `"y"`; results list the two
separately, as in `"decenter x S2..S3"`. Without `last_surface` one surface
moves by itself, which has to be a mirror. Surfaces that move together with a
compensator and those of an element tolerance must be the same, apart, or one
inside the other. Over several configurations each is set once for all, or with
`"per_position": true` anew at each.

`whole_field` (default null) says whether fields on the other sides of the axis
are added to those listed, for the compensators and the metric: null adds them
when a compensator is a `decenter`, `tilt` or `image_tilt`.

Returns, in the metric's SI `units` (`"waves"`, `"m"`, `"rad"` or `""`):

- `metric`, and `better`: `"larger"`, `"smaller"`, or `"nominal"` when any
  departure from the nominal value is a loss;
- `nominal`, and `nominal_fields` at the field-table entries `fields` (from
  0);
- `sensitivities`: for each tolerance the traced, compensated metric at
  +limit and -limit (`plus`, `minus`), its change (`change_plus`,
  `change_minus`), and `loss`, how much worse it gets at the worse one. A
  `DFA` has them along the `orientation` that does most harm (or its own).
  `at_limit` names the compensators that are at their limit at one of the two;
- `rss_increase`: the root of the sum of squares of the larger changes;
- `predicted`: `mean`, `std`, the 50 / 84.13 / 97.72 / 99.87 % `percentiles`
  (the value that share of the builds does at least as well as; for
  `"nominal"` its largest departure), the `cumulative` curve
  (`probability`, `values`) and the `yield` (null without limits), from Monte
  Carlo on a fitted model of second order in the tolerances and compensators,
  with the products of every two;
- `without_cross_terms`: the tolerances (by name) whose joint effect with the
  others could not be worked out and is not in `predicted`; usually none;
- `check`: the estimate against the builds traced exactly: `builds`,
  `failed`, `failures` (`reason`, `builds`), `mean_difference`,
  `rms_difference`, `relative_difference` (of the spread) and `poor`. Null
  when not checked;
- `predicted_fields`, and for each compensator its `nominal` value (the
  nominal lens's own refocus: its best focus need not be the image plane),
  the `mean`, `std` and `max_abs` over the builds, and how far it moved from
  `nominal`: `typical_change` (RMS) and `max_change`. Also its `kind`, `units`
  (`"m"` or `"rad"`) and `limit`, the share of the builds `at_limit`, `same_as`
  (others that do the same to this lens, with which it shares the move) and
  `idle` (it does nothing, and stays);
- `added_fields`: the fields added on the other sides of the axis: `field` (from
  0, after those listed), `x`, `y`, and `of`, the listed one it is an image of;
- `vignetting`: the vignetting factors `[vux, vlx, vuy, vly]` of the pupil
  used for each field, and `reduced_fields`: the numbers (from 1) of the
  fields whose pupil was reduced because the lens does not pass all of it;
- with `rss_budget` (in `units`), `inverse_limits`: the limit at which each
  tolerance alone uses an equal share of the budget.

For the default metric the names from before stay too: `nominal_rms`,
`nominal_field_rms`, `rms_plus`, `rms_minus`, `cumulative.rms`.

**Several configurations.** `configurations` is `"all"` or a list of numbers
(0-based): each build then has the same errors in all of them. Without it only
`configuration` is toleranced. With more than one the result is of the lens as
a whole, which is as good as its worst configuration:

- `configurations`, and `positions`: for each one measured, the result above
  with its `configuration` and `name`;
- `nominal`, `predicted`, `check`: of the value at the worst configuration of
  each build; when `better` is `"nominal"`, of the largest departure from
  the nominal value of any configuration (`nominal` is then 0). The `yield`
  is the share of builds that pass in every configuration;
- `sensitivities`: for each tolerance the row of the `configuration` where its
  `loss` is largest. `rss_increase` is the largest of the configurations.
  `inverse_limits` keep the budget in every configuration, and name the one
  that sets the limit;
- `compensators`: with the `configuration` where each is set (null: once for
  all);
- `without_cross_terms`: those of any configuration.

`fields`, `nominal_fields`, `predicted_fields`, `vignetting`,
`reduced_fields` and `added_fields` are only in `positions`.

Solves and pickups are frozen before tolerancing. A Python target that is
not approved gets a 403.

#### POST /api/lens/tolerance/monte-carlo

Same inputs (`trials` ≤ 500). An exact reference: each trial is perturbed
and traced, its compensators are re-optimized, and the `metric` evaluated.
Returns `values` (for the default metric also as `rms`), `mean`, `std` and
`percentiles` of the `trials` builds that have a value, how many have none
(`failed_trials`, with their `failures`), the `yield` of all builds, those
included, with its 95 % interval `yield_range`, the `compensation` applied,
how far each of the `compensators` moved, and `vignetting`, `reduced_fields`
and `added_fields` as above. Of several `configurations`
these are of the lens as a whole, and each one's are in `positions`; a build
that has no value in one configuration has none as a whole.

#### POST /api/lens/tolerance/defaults

`{ "lens", "configuration": 0, "irregularity": null,
"symmetric_irregularity": null }` → a starting tolerance set for every element.
The values are editable starting points, not a standard. The irregularities (in
fringes) add a `DFA` or a `DFS` to every surface of glass and every mirror;
without them the set has none.

#### POST /api/lens/import

Multipart upload of a Code V sequence file (`.seq`) or a Zemax text lens
file (`.zmx`) → `{"lens", "warnings"}`. The lens keeps the surfaces
(standard, even asphere, odd asphere (Code V `SPS ODD`, Zemax `ODDASPH`), toroid and paraxial,
coordinate breaks), catalog, private (Code V `PRV`) and model glasses (Code V `nd:vd`, Zemax `___BLANK`), stop, clear apertures,
aperture (`EPD`/`FNO`/`NA`/`NAO`, `ENPD`/`FNUM`/`OBNA`), wavelengths with weights, the field table with weights and
vignetting, Code V's image solve (`PIM`) and variables (`CCY`/`THC`), and
Code V's zoom table (`ZOO`), with zoomed variables. `warnings` lists
commands or keywords the file contains that were not interpreted.

#### GET, POST /api/glass-catalogs

`GET` → `{"catalogs": [{"name", "glasses": [{"name", "material", "nd", "vd",
"range_um", "built_in"}]}]}`, the user's imported glass catalogs. `POST`
takes the multipart upload of an AGF catalog, replaces one of the same name
and returns it with `warnings` (glasses left out, and indices that disagree
with the formula). A surface's `material` may be a glass's `name`,
`name_CATALOG` (needed when `built_in`: Kestrova has a glass of that name)
or `material`.

#### DELETE /api/glass-catalogs/{name}

Removes a catalog. Lenses that use its glasses keep them.

#### POST /api/lens/export

`{ "lens", "format": "seq" | "zmx" }` → `{"filename", "content",
"warnings"}`. Solves and pickups the format cannot express here are written
as their current values and listed in `warnings`. Numbers are written to
15 significant digits. An aperture the format cannot hold is written as the
entrance pupil diameter it gives, with a warning. Code V files carry the zoom table; Zemax files
carry configuration 1, with a warning. Code V has no paraxial
(ideal lens) surface, so such a lens can only be written as `.zmx`. Odd
aspheres are written to Code V as `SPS ODD` (every term) and to Zemax as
`ODDASPH` (up to r^8, with a warning beyond). Toroids are written to Zemax
(`TOROIDAL`). Q, Zernike, XY polynomial and diffractive terms (and Code V
toroids), obscurations and non-circular apertures are not written yet: the
surface is written as its base conic and each omission is listed in
`warnings`.

#### GET /api/lens/samples

The reference lenses (published designs the engine is validated against):
a list of `{"id", "name", "description", "citation", "url", "notes"}`.

#### GET /api/lens/samples/{id}

One reference lens: the same fields plus `lens` (the prescription). 404
for an unknown id.

#### POST /api/lens/constraints

`{ "lens" }` → `{"constraints": [...]}`, each with its current `value` and
`satisfied`; null, with the reason in `not_run`, where Python code is not
approved.

#### POST /api/lens/snap-glasses

`{ "lens", "vendors": ["SCHOTT"], "include_inquiry": false }` → the lens with
every model glass replaced by the nearest catalog glass (0.01 in nd counts as
1 in Vd), its glass variables dropped, and `substitutions`
(`[{"surface", "model", "glass"}]`). Re-optimize afterwards.

### Ray Tracing

#### POST /api/trace

Trace rays through an optical system.

**Request:**
```json
{
  "system": { ... },
  "num_rays": 11,
  "aperture_fraction": 1.0
}
```

**Response:**
```json
{
  "ray_paths": [
    {
      "points": [[z, y], ...],
      "ray_type": "chief",
      "wavelength": 5.5e-07
    }
  ],
  "image_position": 0.175,
  "image_height": 0.005
}
```

### Analysis

#### POST /api/analyze

Perform optical analysis.

**Request:**
```json
{
  "system": { ... },
  "num_rays": 11,
  "aperture_fraction": 1.0
}
```

**Response:**
```json
{
  "effective_focal_length": 0.05,
  "magnification": -0.5,
  "image_distance": 0.075,
  "f_number": 2.0,
  "numerical_aperture": 0.124,
  "rms_spot_radius": 0.0001,
  "spot_points": [[0.0, 1.2e-06], ...],
  "is_image_real": true,
  "is_image_inverted": true
}
```

#### POST /api/analyze/diffraction

Diffraction analysis from the real wavefront (FFT PSF and MTF), with the
diffraction limit for the same NA. Afocal systems (image at infinity) are
rejected with 400.

**Response:**
```json
{
  "psf": { "r": [...], "intensity": [...] },
  "encircled_energy": { "r": [...], "energy": [...] },
  "mtf": { "frequency": [...], "mtf": [...], "tangential": [...], "sagittal": [...],
           "diffraction_limit": [...], "cutoff": 363636.0 },
  "airy_disk_radius": 1.34e-06,
  "strehl_ratio": 0.97,
  "rms_wavefront": 2.1e-08,
  "na_image": 0.25,
  "working_f_number": 2.0,
  "diffraction_limited": { "strehl_ratio": 0.97, "criterion": "Strehl >= 0.8 (Marechal)",
                           "is_diffraction_limited": true, ... }
}
```

#### POST /api/analyze/seidel

Seidel aberration analysis.

**Response:**
```json
{
  "spherical_aberration": { "longitudinal": 0.001, "transverse": 0.0001 },
  "coma": 0.0005,
  "astigmatism": 0.0002,
  "field_curvature": 0.0001,
  "tangential_focus": 0.0002,
  "sagittal_focus": 0.0001,
  "distortion": 0.01,
  "seidel_sums": { "S1": ..., "S2": ..., "S3": ..., "S4": ..., "S5": ..., "CL": ..., "CT": ... },
  "real": { "transverse_spherical": ..., ... }
}
```

Third-order values at full aperture and field (meters; distortion is a
fraction); focus positions are relative to the paraxial image. Afocal
systems are rejected with 400.

#### POST /api/analyze/ray-fan

Real-ray transverse ray fans at the system image plane, relative to the
chief ray. Body: `{ "system": ..., "field_fraction": 1.0, "num_rays": 21 }`.

**Response:** `pupil_x` (-1..1), `transverse_t` (y error vs py),
`transverse_s` (x error vs px), `transverse_s_y`, `chief_ray_height`,
`paraxial_image_height`, `field_max` and `field_unit` (`"deg"` for an object
at infinity, else `"m"`). Lengths in meters; null marks a vignetted ray.

#### POST /api/analyze/opd-fan

Same body as `ray-fan`. OPD along the tangential (`opd_t`) and sagittal
(`opd_s`) pupil axes against `pupil`, referenced to the chief ray at the
image plane (meters), plus `opd_rms`, `opd_peak_to_valley` and
`strehl_ratio` over the full 2D pupil and `wavelength`.

#### POST /api/analyze/field-curves

Body: `{ "system": ..., "num_fields": 11 }`. Real tangential, sagittal and
medial foci (relative to the paraxial image, meters), third-order `petzval`,
`astigmatism` and real `distortion` (fraction) at each of `field_fractions`,
plus `field_max` / `field_unit` and `distortion_reference`. A fraction is one
of the object height, for an object at infinity that is of tan(field angle),
and from 90 degrees of the angle itself.

The three endpoints above return 400 when the image is at infinity.


#### POST /api/analyze/aberration

Chromatic aberration analysis.

**Response:**
```json
{
  "wavelengths": [4.86e-07, 5.88e-07, 6.56e-07],
  "image_positions": [0.075, 0.075, 0.074],
  "lca": 0.001,
  "tca": 0.0001
}
```

### Export

#### POST /api/export

Export to various formats.

**Request:**
```json
{
  "system": { ... },
  "format": "zmx"
}
```

**Supported formats:** `zmx`, `seq`, `svg`, `bom`, `sag`, `iso10110`

`zmx` and `seq` convert the component system to its prescription and use
the writers of `/api/lens/export`, adding `warnings` (what the format
cannot carry) to the response. A system the format cannot express, such
as an ideal lens in `seq`, is a 400.

### AI assistant

#### POST /api/ai/interpret

Turn a prompt into commands on the lens (rule-based parser, then Ollama
if `OLLAMA_ENABLED`). Nothing is executed.

```json
{ "lens": { ... }, "prompt": "set thickness of surface 2 to 5 mm" }
```
→ `{ "commands": [{ "action": "set_parameter", "surface": 2,
"parameter": "thickness", "value": 0.005 }], "message": "..." }`.
A prompt it cannot read is a 400 whose `detail` lists examples.

Commands (`backend/ai/lens_commands.py`; surfaces from 0, metres,
radians): `set_parameter {surface, parameter, value}`, `set_material
{surface, material}` (null = air, `"MIRROR"`), `set_axis {surface, axis}`
(`"bend"` or `"return"`, after a tilted mirror), `insert_surface {index,
radius, thickness, material}`, `delete_surface {surface}`, `vary
{surface, parameter, on}`, `set_system {object_distance,
object_at_infinity, object_height, field_angle, entrance_pupil_diameter,
wavelengths}`, `analyze`, `footprint {surface}`, `optimize {variables, constraints,
max_iterations}`, `explain`, `diagnose`, `design {magnification,
wavelength, aperture_diameter}`.

#### POST /api/ai/command

Execute one command on the lens.

```json
{ "lens": { ... }, "command": { "action": "analyze" } }
```
→ `{ "lens", "system", "changed", "warnings", "result", "message" }`.
An edit returns the lens resolved (as `/api/lens/resolve` does) and its
component `system`; `changed` is false for analyze, footprint, explain
and diagnose, which return the lens as sent. An invalid command (an unknown
surface, parameter or glass, deleting the stop, optimizing with no
variables) is a 400 that says why.

#### GET /api/ai/provider

`{ "use_ollama", "model", "ollama_url" }`: whether prompts the parser
cannot read go to Ollama (`OLLAMA_ENABLED`), with its model and URL.

### Projects

#### GET /api/systems

List saved projects.

#### POST /api/systems

Save a project: `{ "name", "system", "lens" }`. `lens` (optional) is the
editor's `LensData`, kept with its variables, solves, pickups,
constraints and merit function. The lens is stored as a versioned
project document ([PROJECT_FORMAT.md](./PROJECT_FORMAT.md)). Saving under
an existing name replaces that project (and its lens, which is cleared
when none is sent).

#### GET /api/systems/{id}

Load a project: `{ "id", "name", "system_json", "lens_json",
"created_at", "updated_at" }`. `lens_json` is the lens itself (not the
envelope), upgraded from whatever project format it was saved in. It is
null for a project saved without a lens, including every project saved
before lenses were kept. A project saved by a newer Kestrova gives 400
with a message asking for an update.

#### DELETE /api/systems/{id}

Delete a project.

### More endpoints

#### Presets and samples

- `GET /api/presets` → the preset systems (id, name, description);
  `GET /api/presets/{preset_id}` → one preset's `system`.
- `GET /api/lens/samples` → the reference lenses (id, name, citation, url,
  notes); `GET /api/lens/samples/{sample_id}` → one with its `lens`
  (404 if unknown).

#### More analyses of a component system

- `POST /api/analyze/through-focus-mtf`: `{ "system", "frequency_mm",
  "field": 0, "defocus_min_mm": null, "defocus_max_mm": null,
  "points": 21, "method": "auto" | "fft" | "hopkins" }` → the wavelength-weighted
  MTF at one frequency against image-plane position (default ±4 λ N'²)
  and the best focus.
- `POST /api/analyze/mtf-vs-field`: `{ "system", "frequencies_mm":
  [10, 30, 50], "points": 11, "method" }` → tangential and sagittal MTF
  from the axis to the largest field.
- `POST /api/analyze/illumination`: `{ "system", "num_fields": 11,
  "num_rays": 21, "focus_points": 21 }` → vignetting from real ray
  bundles, relative illumination (with cos⁴) and MTF maps over field and
  focus.
- `POST /api/validate`: a system → its warnings (overlapping components,
  an object after the first lens, ...).

#### Meshes and radiometry

- `GET /api/cad/formats`; `POST /api/cad/export` `{ "system", "format":
  "stl" | "obj" | "ply", "binary": true }`: meshes of a component
  system. The lens's STEP and IGES solids come from `/api/lens/export`.
  `POST /api/cad/import` (file upload) reads STL and OBJ meshes.
- `GET /api/radiometry/brdf`: the reference BRDF surfaces, each set by
  its total integrated scatter.

#### Projects

`DELETE /api/systems/{system_id}` deletes a saved project; the others are
listed above.

## Error Responses

All endpoints return standard HTTP status codes:

- `200`: Success
- `400`: Bad request (invalid parameters)
- `403`: Refused: a request from another web site, or Python code that is not
  approved or took too long
- `404`: Not found
- `500`: Internal server error

**Error format:**
```json
{
  "detail": "Error description"
}
```

## Security

The API is meant for the user's own computer:

- It has no authentication or rate limiting. Run it on 127.0.0.1, as the
  launchers and the desktop app do, and do not expose it on a network.
- `/api` answers no other web site (403). The Host header must be localhost
  or an IP address, which stops DNS rebinding. An Origin must be this
  computer's or the server's own, and a request that a browser marks as
  coming from another site is refused. No CORS headers are sent. Programs
  that send no Origin, such as curl or Python, are not affected.
- `/api/script/run` executes Python, and `/api/python-targets/approve` lets
  Python targets run, in every request that evaluates the lens. Both answer
  only requests whose client, Host header and Origin are all this
  computer's loopback (127.0.0.1, ::1, localhost). Setting
  `KESTROVA_DISABLE_SCRIPTING` turns both off, and approved targets too.
- Neither runs in a sandbox: the code has all the user's rights.
