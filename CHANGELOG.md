# Changelog

All notable changes to this project will be documented in this file.

## [Unreleased]

Project files are now **format 3**; 0.7.1 and earlier do not open them.

### Added (Huygens PSF and MTF)

- **Huygens PSF and MTF**: the wavelets of the rays are added up on the image
  surface itself, tilted or curved as it may be, at any aperture and field and
  for off-axis exit pupils. In the PSF and MTF tabs choose the method
  **Huygens**; in scripts `lens.huygens_psf` and `lens.huygens_mtf`; in the API
  `/api/analyze/huygens-psf` and `/api/analyze/huygens-mtf`; the assistant
  understands "huygens mtf of field 1 at 50 lp/mm".
- Sampling is automatic. Every result has an estimate of its error, says in words
  what limits it, and tells how far the MTF calculated from the pupil is off.
- Checked against closed forms up to NA 0.98 and against Optiland (VALIDATION.md).
  [OPTICS.md](OPTICS.md#huygens-psf-and-mtf) defines what is summed and when to
  prefer it.
- Limits: the light is scalar; very blurred images are refused; it is not yet a
  merit target or a tolerance metric. Results of the other methods are unchanged.

### Changed (speed of tolerancing)

- Tolerancing an MTF takes less time: with 97 tolerances on a 19-surface
  aspheric lens 1.9 minutes instead of 2.5 at one field, and 3.6 instead of 6
  at the worst of three, on a laptop (Core i7-1255U). TESTING.md has all
  timings.
- Its results change by up to 1e-7 of the MTF, and no longer depend by more
  than about 2e-9 on how many threads the computer's linear algebra library
  uses. Results for other metrics and traced Monte Carlo runs stay the same.

### Added (fields of 90 degrees and more)

- The field of a lens can be **any angle below 180 degrees**, in every
  analysis, in optimization, tolerancing and zooming. Before, angles ended
  short of 90.
- A new field type, **polar angle** (`polar_angle`), states a direction beside
  the x and y axes by its angle to the axis, also beyond 90 degrees.
  [OPTICS.md](OPTICS.md#field-angles-also-of-90-degrees-and-more) defines both
  types exactly.
- From 90 degrees, distortion and the ideal image height are against f·θ,
  because f·tan θ has no value there. Plots, reports and the API say which.
- US 7,046,458, a fisheye for 185 degrees, is analysed over its whole field.
  Its rays agree with ray-optics and Optiland within 1e-12 mm, and its image
  height at 92.5 degrees and the slope of it with the patent (VALIDATION.md).

### Changed (fields of 90 degrees and more)

- A lens without a field table is written to `.seq` and `.zmx` files with the
  fields it is analysed at. The middle one was written as 0.7 of the angle; it
  is 0.7 of its tangent.
- `.seq` and `.zmx` files get a warning where a field may not be read by other
  programs, or cannot be stated and is left out.
- The layout drawing starts the rays from infinity no further from the lens
  than the lens is large. Steep ones left hardly any room for a wide-angle
  lens.

### Fixed (fields of 90 degrees and more)

- Ghost analysis: a ray that a reflection sent nearly square to the axis could
  run backwards to the far side of the next surface. It goes on to the surface
  ahead of it or, where there is none, counts as lost. On the test lenses this
  changes 52 of 14,032 ghost rays, in six lenses, for the outer field.
- The field curvature plot labelled the fields between axis and edge as
  fractions of the angle. They are fractions of its tangent.

### Added (tilted and decentered surfaces)

- Any surface can be tilted and decentered **by itself**, without coordinate
  breaks: the axis after it goes on as if it had not been moved
  (decenter-and-return).
- A tilted mirror can **bend the axis**: what follows stands on the reflected
  axis. A fold mirror is one row, not a mirror between two coordinate breaks.
  [OPTICS.md](OPTICS.md#tilted-and-decentered-surfaces) defines both exactly.
- They work in every analysis, as variables, pickups and zoom rows, in
  tolerancing, in the 2D and 3D drawing, in STEP and IGES files, at
  temperature, in scripts (`lens.set_axis`) and in the assistant ("bend the
  axis at surface 3"). In the editor they are under a surface's details,
  **Position**.
- `.seq` and `.zmx` files get the equivalent coordinate breaks, and say so.
- US 4,265,510, an off-axis three-mirror anastigmat, joins the test lenses. Its
  rays agree with Optiland and ray-optics within 1e-13 mm (VALIDATION.md).

### Changed (tilted and decentered surfaces)

- A tilt or decenter given to a surface that was not a coordinate break did
  nothing before. Now it moves the surface. Projects of 0.7.1 and earlier are
  opened without such values, so **they give the same results as before**.
- STEP and IGES files, the drawing and the 3D view put elements behind a
  coordinate break where the rays meet them. They stood on the straight axis.

### Fixed (tilted and decentered surfaces)

- A coordinate break that tilts first and decenters second lost its order in a
  `.seq` file. It is written as an equal break that decenters first.

### Added (centring when a lens is built)

- New compensators: an element, a group or a mirror moved sideways
  (**decenter**) or tilted (**tilt**), and the **tilt of the image plane**, each
  in x and y and up to a limit. They are solved together with the focus and the
  spaces, in the sensitivities, the estimate with its cross terms, inverse
  limits, the yield and the exact Monte Carlo, for every metric and at all
  zoom positions, where they are set once for all by default.
- **Centring** in the Tolerancing panel adds them. The result shows how far each
  one moves in a typical build and at most, and how often it is at its limit.
- With such a compensator the fields are taken on all sides of the axis, for the
  adjustment and for what is measured: a build with tilts and decenters is not
  the same all round, and centred for one side it can be bad on the other.
  Results with one are therefore not directly comparable to those without. Set
  `whole_field` in the API or a script to compare them on the same fields.
- Two compensators that do the same to a lens share the move, one that does
  nothing stays where it is, and the result says so. Give the focus as well: a
  centring compensator alone is used to refocus, and moves far for it.
- **Results without the new compensators do not change.** With one, a run takes
  about three times as long, for the fields added: a 19-surface aspheric lens
  with 97 tolerances 152 s instead of 52 s for the RMS wavefront.
- A triplet with nine errors that is centred by Optiland's own search has the
  same settings within 1e-6 mm and 1e-7 rad, and the same MTF within 2e-5
  (VALIDATION.md).

### Added (surface irregularity)

- Two new kinds of tolerance, in fringes of 546 nm peak to valley over the
  clear aperture: **DFA**, an astigmatic irregularity, and **DFS**, a
  rotationally symmetric one. Neither changes the power, which DLF has.
  [OPTICS.md](OPTICS.md#tolerancing) says exactly what sag a fringe is.
- They work in the sensitivities, the estimate with its cross terms, inverse
  limits, the yield and the exact Monte Carlo, for every metric, at all zoom
  positions, on spheres, aspheres, toroids and mirrors. The surface is traced
  with the error in its shape, not by a correction of the wavefront.
- An astigmatic error has a random direction in every build, the same at every
  zoom position. Its sensitivity is the one along the direction that does most
  harm, which the table names.
- **Add irregularity** in the Tolerancing panel puts one on every surface.
  The default tolerances have none, so **results with them do not change**.
- ISO 10110 drawings made with your own tolerances (API, scripts) take the
  irregularity in 3/A(B/C) from them. The Drawings tab uses the default
  tolerances, as before: fill the irregularity in there.

### Added (tolerances that act together)

- The quick estimate of tolerancing now has the **cross terms**: what two
  errors do together beyond what each does alone, such as a tilt that undoes a
  decenter. It has them for every pair, also of an error and a refocus, and for
  every metric, all zoom positions and the inverse limits.
- They follow from the rays of the lens with one error at a time (Fermat's
  principle, [OPTICS.md](OPTICS.md#tolerancing)), so no pair has to be traced,
  picked or left out. They are always on.
- **The predicted mean, spread and yield of existing lenses change**, most
  where alignment errors dominate. Over 25 lenses with their default
  tolerances, 100 builds of each estimated and traced, the estimate of a build
  was off by a median of 2.1 % of the builds' spread for the RMS wavefront and
  3.8 % for an MTF; now it is 0.08 % and 0.5 %. The yield of a zoom at an MTF
  limit that 80 % of its builds pass was estimated at 88 %, 92 % and 87 % at
  three positions, and now at 81 %, 82 % and 80 %.
- What is left are products of three errors and more. Where the default
  tolerances are large for a lens the estimate can still be poor: of the 25
  lenses for 2 by the RMS wavefront and 4 by the MTF, against 6 and 6. Three of
  those four have wavefronts too large for the MTF's own model; there cross
  terms do not apply, and the result says so. The check against traced builds
  warns as before.
- Where the cross terms of a tolerance cannot be worked out (behind an ideal
  lens off axis, in a fisheye at 89°) the result names it
  (`without_cross_terms`).
- The MTF of lenses with two errors at once agrees with Optiland within
  2e-5; without cross terms it was off by up to 2e-3 (VALIDATION.md).
- It takes longer: about 3 to 4 times for the RMS wavefront (a triplet 12 s
  instead of 3 s, a 19-surface aspheric lens with 97 tolerances 54 s instead of
  16 s, a five-times zoom at three positions 160 s instead of 50 s, on a busy
  laptop) and about twice for an MTF. The times given below are without cross
  terms.

### Changed (tolerancing)

- The estimate starts from the exact best focus of the lens as designed. It
  started from a refocus of 0, and where the best focus is far from there its
  straight line missed it.
- The estimate of an MTF follows the change of the F-number by an error. Where
  one error takes the MTF of a zoom from 0.82 to 0.07 it was off by 3e-4 and
  is now within 2e-6 of Optiland.
- Exact builds are refocused as far as it takes; a refocus of more than 10 mm
  used to stop short.

### Added (tolerancing all zoom positions)

- A zoom lens is toleranced at all its positions, or at some, in one run. A
  build has one set of errors: the same wrong radius, index, thickness, tilt
  or decentre at every position, added to a zoom spacing's own value there.
- The result has each position (nominal, estimate, yield, worst tolerances)
  and the lens as a whole, which is as good as its worst position. A build
  passes only if it does at every position, so the overall yield is counted
  on the builds and is not the product of the separate yields. The table of
  tolerances and the inverse limits name the position that suffers most.
- **Focus:** set once for all positions, the default, or at each position.
  Once is how a lens is built that holds its focus as it zooms, and the
  cautious choice; at each position suits a lens with autofocus.
- A metric can be measured at one position only while the focus is still set
  for all of them.
- API: `configurations` (`"all"` or a list) for both tolerancing requests and
  `per_position` for a compensator. Scripts: `lens.tolerance(
  configurations="all")`. The editor tolerances all positions unless told
  otherwise.
- At one position of a zoom lens, fringes are now counted over the surface's
  whole clear aperture, the one that covers every position. It was that of
  the position alone, so results of zoom lenses with automatic apertures and
  radius tolerances change; other lenses give the same numbers as before.
- The MTF of a five-times zoom with errors agrees with Optiland within 1e-4
  at three positions, focused at each and once for all (VALIDATION.md), also
  where one error takes most of the MTF.
- Time goes with the number of positions. That zoom, with 133 tolerances at
  all three positions and 20 builds traced as a check, takes about 50 s on a
  laptop for the RMS wavefront, 100 s for the MTF at one field and 160 s for
  the MTF at the worst field.

### Added (tolerancing any metric)

- Tolerancing measures any merit target, not only the RMS wavefront: the MTF
  at a frequency first, and spots, focal length, distortion, rays, Zernike
  terms and Python targets. A field property is taken at one field, or as
  the average or the worst of the field table. The RMS wavefront over the
  whole field stays the default, with the same results as before.
- **Yield:** give the least or largest value a build may have, and the
  analysis estimates the share of builds that pass. The exact Monte Carlo
  counts it, with its 95 % confidence interval.
- The estimate for another metric is compared with 20 builds traced exactly,
  and the result says how far off it is, and when it is poor.
- Builds that cannot be measured (a ray misses a surface, a target has no
  value) are counted with the reason, and do not pass.
- Every build is refocused for the least RMS wavefront over the field
  whatever is measured. Surfaces keep the prescription's numbers in targets
  and in Python code when an element is tilted or decentred.
- MTFs of lenses with manufacturing errors agree with Optiland within 1e-4
  (VALIDATION.md). Measuring an MTF is slower: on a 19-surface aspheric lens
  with 97 tolerances 1 minute at one field and 2.5 minutes at the worst of
  the fields, with the 20 exact builds, against 8 s for the RMS wavefront.
- The tolerance table is ranked by how much worse each tolerance makes the
  metric. A tolerance that only improves it no longer ranks high.
- Scripts: `lens.tolerance(metric=...)` and `lens.monte_carlo(...)`.

### Added (merit targets in Python)

- Merit operands and constraints can use a function you write:
  `target(lens)` gets a read-only view of the lens and returns a number.
  They work with weights, limits, zoom configurations, global search and
  glass substitution ([OPTICS.md](OPTICS.md#targets-written-in-python)).
- **The code runs with all your rights; there is no sandbox.** It runs only
  after you approve it. Opening a project that carries code shows all of it
  and asks. If you refuse, the project works as before and the target is
  reported as not run. An approval holds for that exact code on that
  computer, and the project file says nothing about it.
- Code in the editor needs the same approval, again after each change. The
  assistant can neither write nor approve code.
- An error in the code names the target and the line. A function that takes
  more than 30 seconds is stopped.
- Scripts: `lens.python_target(name, code)` and
  `ks.approve_python_target(code)`.

### Security

- The API answers only this computer's own pages. It allowed every origin
  before, so a web site open in the same browser could read and change your
  projects. Requests from other sites, and those that reach it under a
  host name other than localhost, now get a 403. **A front end of your
  own that is served from anywhere but localhost no longer works.**
- `KESTROVA_DISABLE_SCRIPTING` also turns off Python targets.

### Added (merit targets)

- Twelve new kinds of merit operand and constraint, with the same weights,
  limits and zoom configurations as the others:
  - a real ray at any surface: its position, direction cosines and angles
    of incidence and refraction, for a chosen field, wavelength and point of
    the stop;
  - the diffraction MTF at a frequency, tangential, sagittal or their
    average, for all wavelengths weighted or for one;
  - a Zernike coefficient (Noll, Z1 to Z37) of the wavefront.
- Checked against Optiland on all 27 corpus lens positions (VALIDATION.md)
  and against closed forms. MTF targets are slow: about 45 times the default
  merit on a 19-surface aspheric lens.
- `optics.targets` evaluates any target on a lens outside the optimizer, and
  the scripting API's `lens.value` takes the new kinds.
- The assistant's optimize command takes limits and weighted targets, and
  reads "mtf above 0.4 at 40 lp/mm".

### Changed

- An error while optimizing names the operand or constraint that failed.
- Writing a `.seq` or `.zmx` file warns when the lens has constraints or
  merit operands, which these formats do not get. They were dropped without a
  word.

### Fixed

- In a zoom lens with solves, total-track and thickness targets of
  configurations after the first used the thickness solved for the first.
  **Such lenses optimize to different, now correct, results.**
- Inserting or deleting a surface in the editor keeps constraints and merit
  operands on their surfaces; they stayed on the old row numbers. The
  assistant did so for constraints only.
- "Check" evaluated every constraint with clear apertures in place when one
  of them was an edge thickness. It now always shows what the optimizer
  holds.

### Removed (component model): scripts may need a change
- `OpticalSystem`, the engine's internal model of a lens as components at
  positions along the axis, is no longer part of the Python API (ROADMAP.md,
  Decision 18). The functions `optics` exports take lens data
  (`optics.LensData`) in its place and give the same values. The app, its
  files and saved projects do not change. Importing a removed name fails with
  a message that names its replacement.
- To move a script over:
  - `lens.system()` is gone. Pass the lens data:
    `optics.seidel_analysis(lens.system())` becomes
    `optics.seidel_analysis(lens.data)`. A parameter given by name is now
    `lens`, not `system`.
  - Write an `OpticalSystem(components=[...])` as
    `LensData(surfaces=[LensSurface(...), ...])`, one row per surface, each
    with the thickness to the next. A `ThickLens` is two rows, a `ThinLens` a
    row with `surface_type="paraxial"` and a `focal_length`, a `Mirror` a row
    with `material="MIRROR"`, an `ApertureStop` a row with `is_stop=True`. The
    `Object` is `object_distance` with `object_height` or `field_angle`; the
    `ImagePlane` is where the last thickness ends.
    `optics.lens_data.from_system` converts a system you already have, for as
    long as the internal model exists.
  - `add_component`, `update_component` and the other component functions:
    edit `lens.surfaces`, or use `optics.set_parameter`.
  - `create_default_system`: open a sample, `kestrova.sample(...)`.
  - `validate_system`: `LensData` checks its values when it is built, and
    `optics.resolve` says what cannot be solved.
  - `RayTraceCache`: `optics.trace_rays_batched`.
  - `ThermalAnalyzer`, `thermal_defocus`, `athermalization_check` and
    `temperature_sweep` of `optics.thermal`: `lens.environment(...)`, or
    `optics.environment.environment_table`. Its `focus_shift` is from the
    image plane; subtract the value at 20 °C for the change. The old functions
    knew only whole thick and thin lenses, and gave no focus shift for a lens
    made of surfaces.
  - `generate_lens_drawing`, `generate_iso10110_drawing` and `generate_bom` of
    `optics.io`: `lens.drawings()`, or
    `optics.io.element_drawing.element_drawings`.
  - `lens.optimize` refuses `merit=`, a function of the internal model. Set
    `lens.data.merit`.
- New exports of `optics`: `LensData`, `LensSurface`, `FieldPoint`, `resolve`,
  `get_parameter` and `set_parameter`. A test holds the list of public names.

### Added (standard plots)
- **Footprint** tab: where the beams of the chosen fields and wavelengths
  meet any surface or the image, in any configuration, with the clear
  aperture. Rays that do not reach the image are marked where they are
  lost (here or at a later surface) and counted by surface and cause.
- **Line Spread** tab: the tangential and sagittal line spread, with the
  diffraction limit, the full width at half maximum and the edge spread.
  The Fourier transform of the line spread is the OTF of the MTF tab.
  Images too aberrated for a diffraction calculation are drawn from rays,
  and the tab says so.
- **Distortion grid** in the Distortion & Colour tab: the chief-ray image
  of a square grid of field points against the ideal image, paraxial
  (f·tanθ, or the magnification) or F-θ, with the largest distortion and
  where it is. Displacements can be exaggerated. Chief rays that cannot be
  traced or are blocked are counted.
- The design report has all three ("Standard plots"; `plots` in
  `/api/lens/report`). Each has a scripting call (`lens.footprint`,
  `lens.line_spread`, `lens.distortion_grid`) and a route
  (`/api/lens/footprint`, `/api/analyze/line-spread`,
  `/api/analyze/distortion-grid`). The assistant answers "footprint on
  surface 2".
- Checked against Optiland on all 27 corpus lens positions and samples
  (VALIDATION.md) and against closed forms.

### Fixed (lateral colour in the MTF): results change
- The polychromatic MTF now includes lateral colour. Each wavelength's OTF
  is about its own chief ray, and they were summed without the distances
  between those rays, so a lens whose colours land apart looked sharper than
  it is. Only the tangential MTF of off-axis fields with more than one
  wavelength changes: on 22 of the 27 corpus lens positions, by up to 0.21
  (US 7,280,289 at 40 cycles/mm, from 0.26 to 0.05). It mostly falls; where
  coma and lateral colour offset each other it can rise. This applies
  everywhere the MTF is shown: against frequency, focus and field, in
  reports and in scripts. The distances agree with Optiland's chief rays to
  1e-6 mm on every corpus lens.
- The PSF is the right way up. It was turned by half a turn about the chief
  ray (for every lens but a relay), so coma pointed the wrong way, against
  the spot diagram, and in the polychromatic PSF it was combined with
  lateral colour the wrong way round. The image simulation used the same
  PSF. Encircled energy about the centroid, the Strehl ratio and the MTF of
  one wavelength do not depend on it.

## [0.7.1] - 2026-12-24

This release finishes Phase A of the roadmap. Rays that travel backwards
where two lens surfaces cross are now traced, so Kestrova traces every ray
that ray-optics or Optiland traces on the corpus lenses. **Results change
for lenses whose surfaces cross inside the beam** (first "Fixed" section
below); no other corpus result changes. A lens's aperture can also be an
F-number or NA, and your own glass catalogs can be used.

Project files are now **format 2**, frozen with this release: every later
Kestrova opens them, and 0.7.0 and earlier do not.

Known limits: F-numbers and NAs are paraxial. A `.seq` file holds a user
glass only as indices at the lens's wavelengths, and a `.zmx` file only its
name; both warn. The MTF of a wavefront too steep for 512 samples across the
pupil is not accurate; the MTF panel says so.

### Added (private and user glasses)
- Import your own AGF glass catalogs ("My glass catalogs" under the lens
  table) and use a glass by typing its name. All 13 dispersion formulas are
  read, with the wavelength range, CTE, density and dn/dT. Lens files that
  name such a glass open too.
- `.seq` files with a private catalog (`PRV`) open; they were rejected. User
  glasses are written to `.seq` files the same way.
- A design carries the data of the user glasses in it, so it opens with the
  same indices on any computer.
- `&` at the end of a `.seq` line continues it on the next.

### Added (aperture by F-number or NA)
- A lens's aperture can be given as an image F-number (focal length over
  pupil), a working F-number, an image NA or an object NA, not only as an
  entrance pupil diameter or the stop's size. It is held while the lens is
  edited, optimized or zoomed. The editor has a menu for it, which keeps the
  aperture's size when its type changes, and the assistant and the zoom table
  take it too.
- `.seq` files read and write `FNO`, `NA` and `NAO`; `.zmx` files read and
  write `FNUM` and `OBNA`. Files with these opened without their aperture
  before. At a finite object distance the two programs mean different things
  by F-number, and each is read as its own. An aperture a format cannot hold
  is written as the pupil diameter it gives, with a warning.
- Project files are now format 2. Older projects open as before; Kestrova
  0.7.0 and earlier refuse the new ones rather than drop the aperture.
- Tolerances and temperature start from the pupil diameter such an aperture
  gives: a lens that has been built does not resize its stop.

### Fixed (rays that travel backwards): results change
- Where two lens surfaces cross inside the beam, the rays outside the
  crossing now run back to the next surface, and that path counts
  negatively, as in ray-optics and Optiland. They were rejected. On 11 of
  the corpus's 27 lens positions the spot, vignetting and MTF now include
  them, and automatic clear apertures follow the real rays. On axis nothing
  changes; off axis the MTF moves by up to 0.14, and the RMS spot, which had
  left out the worst rays, grows by up to 9 times (US 7,239,455, from 0.028
  to 0.27 mm). No ray that was traced before has moved. Every ray either program traces, Kestrova traces
  too, and all 99 backwards rays agree with Optiland (VALIDATION.md).
- A lens whose surfaces cross no longer loses those rays, so losing them no
  longer keeps an optimization away from such a lens. Constrain the edge
  thickness where it matters.
- Tolerancing no longer opens a 1 um gap between an element and a stop or
  surface that touches it.

### Fixed (ray aiming)
- Aiming no longer accepts a ray that crosses the stop at the right point
  but belongs to another part of the beam, which a strongly curved lens can
  fold over. At the edge of the field of US 4,787,724 one ray met the image
  135 mm from where it should once backwards rays were traced. Newton's
  method is now kept only while it closes in steadily, on the axis's side of
  every fold; other rays are found by walking out from the chief ray.
- An automatic aperture can no longer take the place of the stop.

## [0.7.0] - 2026-12-23

A release about accuracy and speed. Colour, wavefront and diffraction MTF
now agree with Optiland on every corpus lens, wherever the two can be
compared (VALIDATION.md). That work and the review before it found and
fixed errors in the off-axis MTF, the PSF, the RMS wavefront error and
tolerancing, so **some results differ from 0.6.0**: the sections below
marked "results change" say which and by how much. Tracing and optimizing
are several times faster.

Known limits: Kestrova still does not trace a ray that would have to
travel backwards between two lens surfaces that cross, which the other
programs do (ROADMAP.md, Finishing Phase A, step 5). The MTF of a
wavefront too steep for 512 samples across the pupil is not accurate; the
MTF panel says so.

### Fixed (server)
- A long calculation no longer stops the server from answering other
  requests. Optimization, tolerancing, MTF, global search and every other
  calculating endpoint now run in a worker thread; they ran on the event
  loop, so even `/api/health` waited for them to end.

### Changed (ray trace speed)
- Large ray bundles are traced on all processor cores, as was intended:
  4 to 8 times faster on a Core i7-1255U, and much smaller bundles now
  qualify. Numba's on-disk cache had loaded the serial kernel in place of
  the parallel one. The serial kernel is up to 1.5 times faster too.
- Ray aiming is compiled, and the transverse merit aims and traces all the
  fields of a wavelength together. With the start-plane fix, the
  19-surface aspheric benchmark optimizes in 4.3 s on that laptop (43 s on
  a desktop before these changes). Serial and parallel runs give identical
  results; rays agree with the previous ones to round-off.

### Fixed (FFT MTF off axis): results change
- The FFT MTF off axis is evaluated at each frequency itself. It was
  interpolated between pupil samples, which lowers it wherever the
  image is displaced, as by coma: by up to about 0.07 on the corpus lenses
  at the default 64-sample grid. The method "auto" uses the FFT only where
  surfaces block rays; results by Hopkins integration do not change.
- Where "auto" uses the FFT it now refines the pupil grid, up to 512
  samples, until the wavefront is sampled finely enough. US 2,784,643 at
  its middle field was off by up to 0.39. A wavefront too steep for 512 samples
  is still reported as such. These fields take longer: up to about 10 s
  in the worst corpus case.

### Added (validation)
- Colour, wavefront and MTF are compared with Optiland on every corpus lens
  and reference sample, at every design wavelength and field
  (VALIDATION.md).
- The two lenses with odd aspheres now agree with Optiland to 1e-6 mm: it
  is given every coefficient, which a Zemax file has no room for.
- The comparisons use Optiland 0.7.0 (was 0.6.3).

### Fixed (off-axis MTF and PSF): results change
- Off-axis MTF, PSF and encircled energy use the field's own pupil scale.
  They used the on-axis numerical aperture for every field, but off axis
  the pupil is foreshortened, more along the field than across it, so the
  MTF was too high and the PSF too small. The error grows with the field
  angle: up to 0.27 in tangential MTF at the edge of an F-theta lens
  (US 4,707,085, 53 degrees), now 0.003. **On-axis results do not change;
  every off-axis MTF does.** The cutoff frequency reported is still the
  on-axis one; off axis a perfect lens reaches zero below it.

### Changed (MTF method): results change
- The MTF uses Hopkins integration by default instead of the FFT, whose
  64-sample grid is good to about 3e-3 for a nearly perfect lens but
  aliases for an aberrated one: on axis at 10 cycles/mm the double Gauss
  US 2,784,643 showed 0.52 where the MTF is 0.05. Where surfaces block rays it still
  uses the FFT. This is the new method "auto" of the MTF endpoints, the MTF
  panel, the scripting API, reports and corpus snapshots; results name the
  method that ran. "fft" and "hopkins" can still be chosen.
- Hopkins integration is much faster on an unclipped pupil: it fits the
  wavefront to several hundred rays instead of tracing every quadrature
  point.
- Removed `optics.pupil.polychromatic_mtf`;
  `optics.mtf_analysis.polychromatic_otf` replaces it.

### Fixed (RMS wavefront error and Strehl ratio): results change
- Both are integrated by Gaussian quadrature over the round pupil. They
  were averages over a square grid of as few as 21 samples, which follows
  the pupil's edge badly: typically 1 % off, up to 4 % (Strehl up to
  0.013), and different from one analysis to the next. They no longer
  depend on the number of rays asked for. Where surfaces block rays they
  are good to about 0.1 %.
- The RMS wavefront error now has tilt removed as well as piston, as the
  optimizer and the tolerancer already did. Off axis it is lower than
  before, by the tilt that only moves the image. The Strehl ratio is still
  the intensity at the chief ray's image point.
- `optics.pupil.pupil_statistics` replaces `strehl_ratio`,
  `WavefrontGrid.rms` and `PSFResult.strehl`.

### Fixed (Airy radius)
- The Airy radius uses the exact first zero of J1, 0.609835 lambda / NA
  (1.219670 lambda N), instead of 0.61 and 1.22: 0.03 % smaller. So do the
  coherence width and the ghost analysis.

### Changed (ray aiming)
- Aimed rays cross the stop at their target to round-off (about 1e-15 of
  the stop radius) instead of 1e-10, in the same time. Results change in
  the eighth digit at most, except the MTF of lenses with over 100 waves
  of aberration (up to 4e-6).

### Changed (Hopkins MTF)
- The integration converges to round-off on an unclipped pupil. It stalled
  near 3.5e-5 for every lens. The number of nodes is now chosen from the
  wavefront (a fixed 48 was off by up to 0.04 at 13 waves); a number can
  still be given, up to 256. Results carry `resolved`, which is false when
  the wavefront is too steep for the method, Hopkins or FFT.

### Fixed (tolerancing)
- Lenses that do not pass the whole pupil at every field can be toleranced.
  They stopped with "Rays fail in the perturbed system", 13 of the corpus's
  lens positions among them. Such fields now use the part of the pupil that
  the lens passes as designed and at every limit; the results
  (`reduced_fields`, `vignetting`) and the panel name them. Results of
  lenses that worked before do not change.
- A tolerance limit too large for the lens is an error that names it.
- Fringes on a surface whose clear aperture is listed larger than its
  sphere are counted over the beam's footprint.
- The default tolerance set works for lenses with Mangin mirrors.

### Fixed (glass substitution)
- `/api/lens/substitute-glasses` answers 400, not 500, for a surface number
  that does not exist.

### Fixed (optimizer and tolerancer)
- Rays start near the lens while its clear apertures are not known yet.
  The optimizer and the tolerancer gave such surfaces a 100 m aperture,
  which put the start of the rays 200 m from the lens. Round-off there
  made good rays fail and most of the trace time went into retrying them.
  In the corpus, the merit of US 10,330,892 falls 189-fold because no ray
  fails any more, and US 7,046,458 and US 7,684,127 can be optimized at
  all. Optimizing gives different (better) results where rays failed.
- Aiming at wide angles no longer depends on where the rays start, and
  reaches further: US 7,280,289 traces to 80 degrees instead of 71.
- Automatic clear apertures change on two corpus lenses, where rays failed
  before: the front surface of US 7,684,127 goes from 25.5 mm (more than
  its radius) to 6.4 mm, and US 10,330,892 changes by up to 2.5 %.

### Removed (engine API)
- `optics.surfaces`, `optics.mechanical` and `optics.glass_optimization`,
  with the names `optics` exported from them (ROADMAP.md, Decision 18).
  The app did not use them. `optics.glass_expert` picks glasses for a
  lens, `optics.merit` builds merit functions, and
  `optics.io.element_drawing` makes ISO 10110 drawings.
- `optics.high_order_analysis`, which only bundled `ray_fan`, `opd_map`,
  `field_curves` and `zernike_from_rays`; call those instead.
- Functions nothing used: `system_to_rows` and `rows_to_system`
  (`optics.io.prescription`), `search_materials` and `get_glass_map_data`
  (`optics.materials_expanded`), `Material.absorption_coefficient`,
  `analysis.object_numerical_aperture` and
  `radiometry.lambertian_intensity_to_radiance`.

## [0.6.0] - 2026-12-21

A release about trust. Kestrova is now compared with two other programs,
ray-optics and Optiland, on every corpus lens, and VALIDATION.md lists
every comparison, every known difference and what is not validated yet.
That work found and fixed an error in ray aiming. Also new: a versioned
project format, much wider reading of OpticStudio and Code V files, and
release builds from pinned dependencies.

Known limit: Kestrova does not trace a ray that would have to travel
backwards to reach the next surface, where two surfaces cross. The other
two programs trace such rays (16 of them on 9 lens positions in the
corpus); see ROADMAP.md, Finishing Phase A.

### Fixed (ray aiming)
- Rays from an object at infinity are aimed to 1e-10 of the stop radius.
  The convergence test used the object's nominal distance (1e6 m) as its
  round-off scale, so rays could miss their stop target by up to about
  1e-5 mm, and edge rays differed from ray-optics and Optiland by up to
  4e-6 mm at the image. Every ray Kestrova and ray-optics both trace now
  agrees to 7e-9 mm. Optiland agrees to 7e-7 mm, except on three lenses:
  one where Optiland alone differs (by 1.6e-6 mm), and two with odd
  aspheres whose Zemax file drops terms (ROADMAP.md, A8). Results that
  depend on aimed rays move very slightly; the largest change in the
  corpus is 0.002 in MTF, at the full field of a heavily aberrated zoom.

### Added (desktop app)
- A warning when the engine runs without its compiled ray trace. Intel
  Macs are unsupported: the installer is still built, but tracing,
  analysis and optimization are much slower there. `/api/health` reports
  `features.compiled_trace`.

### Changed (dependencies)
- Release builds install `backend/requirements-lock.txt`: every package
  pinned, with hashes, so results do not change with an upgrade of
  NumPy, SciPy or Numba. pytest and httpx moved to
  `backend/requirements-dev.txt`, which developers install instead of
  `requirements.txt`. uvicorn 0.55 and python-multipart 0.0.34 are the
  new minimums; Python 3.11 is still supported.

### Added (validation)
- Closed-form checks of prescriptions: Welford's thin-lens Seidel sums,
  a plane-parallel plate's exact focus shift and Seidel sums, and an
  ellipsoidal mirror's perfect focus-to-focus imaging
  (`test_closed_forms`).
- Kestrova against ray-optics and Optiland on every corpus lens and
  sample: first-order values to 1e-8 relative and real rays to 1e-6 mm at
  the d line. The programs run in their own environment
  (`tools/reference_inputs.py`, `tools/reference_programs.py`); their
  results are committed and CI compares against them
  (`test_reference_programs`).
- Ten expired patents added to the corpus (a Cooke triplet, a microscope
  objective at a finite object, a Tessar, a retrofocus, an apochromat, a
  telescope objective with two rear groups, an F-theta lens, a CRT
  projection lens with plastic aspheres, a Nagler eyepiece and a second
  zoom), each checked against the values it states. The corpus takes a
  finite object, indices at another line, and new stated quantities
  (image distance, magnification, group power and focal-length ratios,
  Petzval sum and radius).
- VALIDATION.md, the validation report, generated by
  `python -m tools.validation_report`.

### Changed (project files)
- Projects are stored as a versioned document (`format_version`, a
  committed JSON Schema per version; see PROJECT_FORMAT.md). Projects
  saved before open unchanged; a project from a newer Kestrova is refused
  with a message instead of being read with parts dropped.

### Changed (lens files)
- `/api/export` writes `.seq` and `.zmx` with the same writers as
  `/api/lens/export` and returns their `warnings`. The legacy writers and
  readers `optics.io.export_seq`, `export_zmx`, `import_seq` and
  `import_zmx` are removed; use `optics.io.lensfile`.

### Removed
- Non-sequential tracing, which was not connected to the lens: the
  `optics.nsc` tracer, `optics.nonsequential` (stray-light paths and PST
  on component systems), the non-sequential `optics.components` (fold
  mirror, prism, splitter), and the endpoints `/api/nsc/trace`,
  `/api/nsc/examples`, `/api/analyze/straylight` and `/api/analyze/pst`.
  The code is kept at the git tag `archive/non-sequential`. Ghost
  analysis is unaffected.
- The CAD meshes moved from `optics.nsc.cad` to `optics.cad`.

### Docs
- README and TESTING.md state what the tests check against, and which
  checks compare the engine with itself; README lists what `.seq` and
  `.zmx` reading covers. ROADMAP.md is rewritten around the 1.0 plan.

### Added (lens files)
- Zemax files saved by OpticStudio open correctly:
  - UTF-16 files open in the script API too, not only through the app;
  - only the field and wavelength slots FTYP says are in use are read
    (OpticStudio stores 24 wavelength slots, so 21 extra wavelengths were
    read);
  - field type 3 (real image height) is read as paraxial image heights,
    with a warning; it was read as angles;
  - apertures follow OpticStudio, which clips rays at CLAP/FLAP apertures
    and not at semi-diameters: a semi-diameter without an aperture reads
    as automatic (every one was fixed), and CLAP's minimum radius as an
    obscuration;
  - an object-space NA aperture (OBNA), several configurations,
    coatings, hidden surfaces and a non-default environment are reported,
    and the keywords not interpreted are listed on one line.
- Zemax files written by Kestrova give each clear aperture a circular
  aperture (`CLAP`), carrying a central obscuration, so OpticStudio clips
  rays where Kestrova does; odd aspheres are written as `TYPE ODDASPHE`.
  Every corpus lens goes through a Zemax file in the tests.
- Code V material names: SPECIAL catalog materials (crystals, plastics,
  water) read as Kestrova's own, discontinued Schott and Ohara glasses as
  their lead-free successors, fictitious glass codes (`611.572`) and
  six-digit catalog codes, each with a warning where the data differ.
  Glasses from a private catalog (PRV) are rejected with a message.
- Code V apertures with a surface or qualifier: `CIR Sk r`, and
  `CIR [Sk] OBS r` as the surface's central obscuration, which Code V
  files now also carry when written. `CIR EDG` (an edge aperture) and
  other qualifiers are listed in the warnings; they made reading fail.
- Code V files carry the zoom table: `ZOO n` and one `ZOO` row per zoomed
  radius, thickness, conic, aperture, decenter, object distance, pupil or
  field, and `THC`/`CCY Sk Zi 0` for zoomed variables. Configuration names
  and weights travel in a comment line Code V ignores.
- Odd aspheres in Code V files, as Code V's odd polynomial (`SPS ODD`
  with `SCO` coefficients and `SCC` variables), numbered per Code V's
  reference manual. They were dropped with a warning.
- Every corpus lens and reference sample is written to a Code V file, read
  back and checked against its regression snapshot
  (`test_corpus_lensfiles`), with no warnings either way.

### Fixed (lens files)
- Mirrors in Code V's own files (`S r t REFL`, the flag in the glass
  position) failed to import.
- Code V and Zemax files are written at full precision (15 significant
  digits). Numbers were rounded to 6 decimals, which moved results by up
  to 7 parts in 10,000 (Hubble's 5-arcminute field was written as
  0.083334 degrees).

### Fixed (ray tracing)
- Rays meet strongly aspheric surfaces where Newton's method from the
  base conic diverged: such rays (and only those) are found by
  bracketing the first crossing along the ray, then polished. The edge
  field of an eight-element camera lens traced no rays before; it now
  traces, and the lens optimizes. The compiled and NumPy traces do the
  same, step for step.

### Added (regression corpus)
- Three more patent lenses: an eight-element 19-surface aspheric camera
  lens (US 10,330,892), a five-times zoom at three positions
  (US 8,154,801) and a Mangin-mirror catadioptric telephoto
  (US 8,767,318). The corpus format takes mirrors, zoom positions, group
  focal lengths and total track. Values a patent prints that the engine
  does not reproduce are recorded with the reason rather than checked.
- `python -m tools.benchmark_optimize`: an optimization of the long
  aspheric lens with the compiled and NumPy traces (43 s against 7.6
  hours).

## [0.5.0] - 2026-11-30

The prescription is now the whole program: the Lens Data Editor, its
optimizer and tolerancer, and the AI assistant all work on the
surface-by-surface lens, and the old component editor is gone. Also new:
global search, merit functions, configurations, polarization and
environment analysis, CAD export, the scripting API, design reports and
ISO 10110 drawings, every surface type in the compiled ray trace, robust
ray aiming at wide angles, a regression corpus of patent lenses, and the
Apache 2.0 licence.

### Fixed (ray aiming at wide angles)
- Real-ray aiming converges on fisheye and wide-angle lenses at wide
  field angles. Before, it started from the paraxial entrance pupil and
  failed erratically beyond about 35 degrees, because the real pupil
  moves far from the paraxial one there and only a narrow band of start
  points gets a ray through to the stop. Rays the usual iteration
  misses are now found by walking the chief ray out from the axis and
  each ray out from the chief ray, with a damped Newton step; at fields
  beyond about 63 degrees the start plane is moved back so that it no
  longer cuts through the lens. Where the usual iteration converges,
  nothing changes.
- The corpus fisheye, US 7,046,458, is analysed to 89 degrees (angle
  fields end at 90). US 7,684,127 is analysed at its full 80.3 degrees.
  US 7,280,289 is analysed to 60 degrees: two surfaces of its
  transcription intersect in the path of the wider fields.

### Added (regression corpus)
- A regression corpus (`backend/tests/corpus`) with two layers of tests.
  Five patent examples (a 292 mm telephoto, a 100 mm Gauss lens, a
  fisheye and two wide-angles) are checked against the focal length,
  back focus, exit pupil and lens length their patents state, within the
  rounding of the printed prescription. Frozen snapshots of first-order
  data, real rays, spots and MTF for those and the five reference samples
  catch any change in results; `python -m tools.corpus_snapshot`
  regenerates them.

### Changed (saved projects)
- Saved projects (the Projects panel and the header's Save/Load) keep
  the lens with its variables, solves, pickups, constraints,
  configurations and merit function; before, they kept only the
  resolved system. Loading resolves the lens so the editor and the
  analyses agree. Projects saved before open as before.
- `POST /api/systems` takes an optional `lens`, and
  `GET /api/systems/{id}` returns `lens_json`. Existing project
  databases gain the column on first use.

### Removed (the old component model)
- The component editor and its optical bench, and the panels that
  worked on the component system: optimization, Advanced Optimization,
  tolerance, comparison, the component ghost analysis (Ghosts tab) and
  the engineering report (Report tab). The Lens Data Editor, the lens
  ghost trace and the design report cover them.
- Their endpoints: `/api/optimize`, `/api/optimize/hybrid`,
  `/api/optimize/high-yield`, `/api/optimize/constraints`,
  `/api/sweep`, `/api/batch`, `/api/tolerance`, `/api/compare`,
  `/api/report`, `/api/analyze/ghosts` and `/api/analyze/ghost-paths`.
- AI endpoints the app did not call: `/api/ai/chat`, `/brief`,
  `/design-rules`, `/explain`, `/suggest`, `/nl-to-prescription`,
  `/verify`, `/verify/claims`, `/verify/prescription`, `/verify/full`
  and `/providers`, with their modules and the `AI_*` environment
  variables (the assistant uses `OLLAMA_*`).
- Engine modules: `optimization`, `advanced_optimization`, `tolerance`,
  `ghost`, `batch`, `report`, `standards` and `multiconfig` (the lens
  optimizer, `tolerancing`, `ghost_trace` and the lens configurations
  replace them). `ray_aberration_residuals` moved to `optics.fields`.
  Three engine exports that pointed at missing functions are gone.

### Changed (AI assistant design)
- "design" lays out ideal lenses for the target magnification in closed
  form (one lens for a negative magnification, a two-lens relay for a
  positive one) with an image solve, instead of a random search.

### Fixed
- Loading a saved system (Save/Load or Projects) puts it in the Lens
  Data Editor too; before, only the analyses showed it.

### Added (licence)
- Kestrova is licensed under the Apache License 2.0 (LICENSE, with
  copyright and data attributions in NOTICE). The desktop installers
  carry both files, and the package metadata says Apache-2.0 (the
  desktop app's said MIT).

### Changed (AI assistant)
- The AI assistant works on the lens in the Lens Data Editor instead of
  the component system. It sets surface parameters and materials,
  inserts and deletes surfaces, marks variables, sets system data,
  optimizes (with constraints such as "holding focal length 50 mm"),
  analyses, explains, diagnoses and designs. Its edits come back
  resolved, drive the analyses and can be undone in the editor.
- `/api/ai/interpret` and `/api/ai/command` take and return a `lens`
  (`LensData`) instead of a `system`; the command response adds
  `changed`. The commands are in `ai/lens_commands.py`.
- Surfaces in prompts are numbered as in the editor; lengths without a
  unit are millimetres and angles degrees.

### Changed (ray trace speed)
- The compiled ray trace now handles every surface type, on lenses and
  mirrors: even and odd aspheres, Q aspheres, XY polynomials, Zernike
  surfaces, toroids, diffractive surfaces and ideal lenses. Before, any
  surface other than a sphere or conic sent the whole lens to the NumPy
  trace.
- Q aspheres, Zernike surfaces and toroids have analytic slopes (they
  were finite differences), so rays through them are exact to round-off.

### Changed (interface)
- The Lens Layout tab opens first (the optical bench is gone, see
  Removed).

### Removed
- `optics/quality.py` and `optics/advanced_opt/`, which nothing used:
  `image_quality.py` and `global_lens.py` do their work.

### Added (CAD, layout and editor)
- STEP and IGES export of the lens (Lens Data Editor, `/api/lens/export`
  formats `step` and `igs`): each element and mirror as a solid of
  revolution in place, exact spheres and planes, aspheres as B-spline
  surfaces of revolution within 10 nm of the sag, flat lands and a
  cylindrical edge out to the outer diameter. STEP AP214 closed B-rep
  solids; IGES 5.3 surfaces of revolution. Checked by reading the files
  back in OpenCascade (valid solids, the closed-form volumes).
- Lens Layout tab (`/api/lens/layout`): a 2D section with the true surface
  shapes and the meridional ray fan per field, and a 3D view of the
  elements and the marginal ray ring, turned by dragging.
- Undo and redo for the lens data editor: edits, resolves, optimizations
  and imports, from its own buttons or Ctrl+Z / Ctrl+Shift+Z (which act on
  whatever was edited last; text fields keep their own undo).

### Changed (desktop app)
- The compiled ray trace caches its kernels across launches in the
  user's data folder, and loads them in the background at startup: the
  first analysis after a launch takes about 1 s instead of about 15 s.
- The engine imports its modules on first use: the server is ready about
  1.5 s sooner.
- Smaller install: only the English Electron locale (-41 MB); the engine
  leaves out Numba's GPU support, type checkers, SymPy and Pillow.
- Windows builds can be signed with Azure Trusted Signing (or a
  certificate file); signed builds are verified before upload, and every
  installer gets a SHA-256 checksum file.

### Changed (documentation)
- README, QUICKSTART, USER_GUIDE, ARCHITECTURE, DEVELOPMENT, TESTING and
  CI_CD rewritten for the current app (the Kestrova name, the lens data
  editor workflow, every analysis tab, environment variables, the release
  steps); API_REFERENCE documents every endpoint and the security model;
  OPTICS.md describes the CAD solids, layout and ISO 10110 drawings.
- The launchers, the API title and module docstrings use the Kestrova
  name.

### Fixed
- The header Undo moved the undo history back but kept showing the same
  system (it applied the state from before the undo).
- The frozen engine failed to start with SciPy 1.18 (its array-API layer
  moved); the build now collects it wherever SciPy keeps it.

### Added (scripting, reports and drawings)
- Python scripting API (`import kestrova as ks`, see SCRIPTING.md):
  open, edit, analyse, optimise, tolerance and save lenses from scripts.
- Script tab: a console that runs Python with the API on the editor's
  lens, each run in its own process with a time limit; the resulting
  lens can be sent back to the editor. It answers only Kestrova's own
  pages on this computer.
- Design report (Report tab, `lens.report()`, `/api/lens/report`): system
  data, first order, prescription, field performance, MTF, Seidel sums,
  tolerance budget and element drawings in one self-contained page,
  saved as PDF (the desktop app writes the file) or HTML.
- ISO 10110 element drawings (Drawings tab, `/api/lens/drawings`): a
  to-scale section with centre and edge thickness, and the surface and
  material data with 3/ and 4/ codes from the tolerance set.

### Fixed
- A stop on a concave front surface that is not the limiting aperture
  (for example after an air space changes) no longer loses every
  off-axis ray: the flat aperture standing in for it sits at the
  surface's rim, not inside the surface.

### Added (physical optics and environment)
- Polarization ray tracing through the prescription:
  - Fresnel losses at bare surfaces, thin-film coatings per surface;
  - pupil maps of transmittance, diattenuation and retardance;
  - system transmittance per wavelength (Polarization tab; a coating
    editor in the surface details).
- Temperature and pressure analysis of the prescription:
  - glass dn/dT and CTE, the air index, housing expansion;
  - focus drift against depth of focus, and every analysis can run at
    temperature (Environment tab).
- Ghost analysis of the real prescription: every double reflection traced
  exactly with coating or Fresnel reflectances (Ghosts tab).
- Gaussian beam propagation through the prescription's ABCD matrix, with
  M^2 (Gaussian Beam tab).
- Image simulation with a wavelength-weighted PSF, and an Image Simulation
  tab.

### Added (desensitizing and glass substitution)
- Desensitized optimization (`merit.desensitize`, wavefront merit): the
  predicted wavefront degradation under a tolerance set is added to the
  merit, so the optimizer trades nominal quality for buildability; the
  merit report lists it per tolerance.
- Glass expert (`/api/lens/substitute-glasses`): nearby catalogue glasses
  tried on each glass with re-optimization, keeping those that lower the
  merit. In the lens editor: a Desensitize option in the merit panel and a
  "Substitute glasses" control.

### Added (global search)
- Global search on the lens prescription (`/api/lens/global-optimize`):
  constrained local optimizations from Sobol-spread starts. It returns the
  distinct feasible designs, best merit first, and can run starts in
  parallel processes. In the lens editor, "Global search" lists the designs
  found and loads the chosen one.

### Added (merit functions)
- Merit function choices (`lens.merit`): transverse ray error from the
  chief ray or the spot centroid, or wavefront variance; pupil rings; the
  image term's weight; and weighted operands (Code V's user constraints in
  the error function) for any property (`/api/lens/merit`).
- New properties for operands and exact constraints, at a chosen field:
  distortion, chief-ray angle, real image height, RMS spot, RMS wavefront,
  lateral colour. Also axial colour and Seidel S-I to S-V.
- Lens editor: a Merit function panel (image term, sampling, operands with
  current values, Evaluate). Constraints take the new properties and a
  field. The optimize report shows a wavefront merit in waves.

### Changed
- The default merit's field and wavelength weights are normalised to sum
  1, so the reported RMS spot is the weighted RMS over the field table
  (before, the squares were summed over fields). The optimum is unchanged.

### Added (configurations)
- Multi-configuration lenses (zoom positions, focus settings, alternate
  fields): a zoom table of surface or system parameters with one value per
  configuration, analyses of any configuration with apertures covering all
  of them, optimization of every configuration together (zoomed variables,
  per-configuration constraints) and tolerancing of one configuration
  (`/api/lens/configurations`; `configuration` on resolve, optimize and
  tolerance requests). In the lens editor, a Configurations panel edits the
  table, picks the configuration the analyses show and compares their
  first-order data; constraints take a configuration.

### Fixed
- The optimizer took the whole constraint-correcting step even when a
  strongly curved constraint (a focal length against a spacing) made it
  overshoot, and stalled; it now also tries half and quarter steps. A merit
  that starts at zero (ideal lenses) no longer turns round-off into steps.

### Added (follow-up)
- Mirrors with aspheric, odd aspheric, Q, toroidal, Zernike and XY
  polynomial shapes (off-axis and freeform mirrors), read back from the
  component model; validated by a paraboloid's perfect focus and a toroidal
  mirror's two focal lines.

### Changed
- Hopkins MTF integration splits its quadrature at the edges of blocked
  parts of the pupil and integrates all frequencies together: an obscured
  pupil's MTF now matches O'Neill's to 5e-4 at the default sampling (was
  about 4e-3) and runs about 4x faster, and unobscured lenses are no
  slower.

### Added (surface types)
- Lens editor surface types: Q asphere (Forbes Qbfs / Qcon), toroid and
  cylinder, Zernike sag on a base conic, XY polynomial freeform and
  diffractive (radial phase on a curved base), each with its terms as
  variables. A "Surface details" panel under the table edits the terms
  (also the even and odd asphere coefficients, which had no editor), the
  normalisation radius and the clear aperture.
- Central obscurations and rectangular / elliptical clear apertures on any
  surface, in the NumPy and compiled tracers; a chief ray behind an
  obscuration still serves as the wavefront reference.
- Zemax toroids (`TOROIDAL`) read and written.

### Fixed
- The Forbes Qbfs basis was built with a quadrature that dropped its end
  points, leaving the polynomials about 3e-4 off orthonormal; it now
  matches Forbes' recurrence to round-off.
- Edge-thickness constraints included only even aspheric terms; they now
  use each surface's full sag (odd asphere terms were left out before).

### Added (validation)
- Reference lenses with their published results: a Geiser triplet and a
  US 7,535,658 phone lens (checked against ray-optics' first-order data,
  paraxial rays, Seidel sums and exact real rays), a Smith double Gauss, a
  Kidger Petzval and the Hubble Space Telescope (`optics/reference_lenses.py`,
  `tests/test_reference_lenses.py`). In the lens editor, "Samples" opens
  any of them with its source (`/api/lens/samples`).
- Odd aspheres (r^3 .. r^19 on top of the even terms) in the lens editor,
  the optimizer and tolerancing; read and written as Zemax `ODDASPH`.

## [0.4.0] - 2026-11-07

### Added (file interchange)
- Code V (.seq) and Zemax (.zmx) lens files read into and written from the
  surface prescription, keeping wavelength weights, the full field table
  with weights and vignetting, model glasses, coordinate breaks and (Code V)
  the image solve and variables; anything not carried over is reported
  (`/api/lens/import`, `/api/lens/export`). In the lens editor: "Open .seq
  / .zmx" (the lens is resolved straight away) and "Save .seq" / "Save .zmx",
  with the warnings listed under the table.

### Added
- Lens data editor: constraint rows (EFL, BFL, working F-number,
  magnification, track, centre and edge thickness) with a current-value
  check; nd / Vd variables on model glasses and snapping to catalog glass;
  an optimization report (constraints, RMS before and after, convergence
  chart); a tolerancing panel (default or edited tolerances, refocus limit,
  sensitivity table, predicted distribution, inverse limits from a budget,
  and an exact Monte Carlo check).

- MTF tab: wavelength-weighted MTF curves, through-focus MTF and MTF
  across the field, by FFT or Hopkins direct integration
  (`/api/analyze/mtf`, `/through-focus-mtf`, `/mtf-vs-field`).
- PSF tab: wavelength-weighted diffraction PSF per field (linear or log),
  encircled and ensquared energy against the diffraction limit, 80 %
  energy radius and Strehl per wavelength; blur wider than the diffraction
  window is flagged (`/api/analyze/psf`).
- Distortion & Colour tab: distortion, F-θ distortion, lateral colour per
  wavelength and relative illumination against field
  (`/api/analyze/field-plots`).
- The app shows the name Kestrova and its real version.

### Fixed
- Tolerancing reports the nominal lens's own refocus separately from what
  tolerances add (`nominal`, `max_change`); `max_abs` mixed the two.

## [0.3.0] - 2026-10-28

### Added (desktop)
- Windows and macOS (Apple Silicon and Intel) installers with the optics
  engine bundled (Python, NumPy, SciPy and Numba frozen with PyInstaller),
  built and smoke-tested in CI and published for version tags. Unsigned
  for now. Projects are kept in the per-user data folder.
- Backend tests run on Ubuntu, Windows and macOS.

### Fixed (accuracy and data integrity)
- Glass data rebuilt from the vendors' own catalog files: 820 SCHOTT, OHARA,
  HOYA and CDGM glasses (the 0.2.0 entry's "321 materials" and per-kg costs
  were not catalog data). Literature materials now cite their sources;
  unknown properties are left empty instead of estimated.
- New sequential engine: exact 3D real-ray tracing with ray aiming; ideal
  thin lenses are now aberration-free at every conjugate.
- Seidel sums per Welford; PSF/MTF from the real wavefront by FFT; the
  diffraction limit uses Strehl >= 0.8 (Maréchal).
- Relative illumination from the projected solid angle of the real bundle
  (matches the exact off-axis disk irradiance).
- Tolerancing adds errors to nominal values; compensators re-optimized.
- Coatings (transfer matrix), polarization, Gaussian beams, fibers, GRIN,
  non-sequential tracing, ghosts and PST corrected; invented presets and
  reference designs removed.
- CAD export writes real lens meshes (STL/OBJ/PLY); STEP/IGES writers that
  produced invalid files now refuse.
- API returns null for infinite values (afocal systems) instead of failing.
- Tests rewritten against independent references.

### Fixed (tests)
- Tolerancing: a compensator that does not improve the metric no longer
  moves to an arbitrary point.
- Backend coverage raised to the 80% target with tests against independent
  references (Zernike tables, exact Strehl, tilted-plate shift, lensmaker,
  mesh volume, compiled kernel versus NumPy).

### Added (Code V parity)
- Fast tolerancing of a prescription (Code V TOR style): DLF, DLR, DLT,
  DLN, DLV, surface and element decenters and tilts, back-focus and
  thickness compensators, a sensitivity table, the predicted RMS wavefront
  distribution and inverse sensitivity, plus an exact Monte Carlo reference
  (`/api/lens/tolerance`, `/tolerance/monte-carlo`, `/tolerance/defaults`).
- Perturbed glasses (`PERTURB:<glass>:<dn>:<dVd>`) with exact nd and Vd
  shifts.
- Constrained optimizer (Code V style): exact EFL, BFL, F-number,
  magnification, track and centre/edge-thickness constraints by damped least
  squares on the KKT system; radii varied as curvatures.
- Model glasses (`MODEL:<nd>:<vd>`, normal-line partial dispersion) as
  variables inside the catalog glass map, and snapping to the nearest real
  glass (`/api/lens/snap-glasses`, `/api/lens/constraints`).

### Removed
- STEP/IGES "full" importers: they turned B-rep vertices into arbitrary
  triangles (STEP) or loose points (IGES) rather than the model's geometry.
  STEP and IGES import now refuse with a clear message (convert to STL/OBJ).
- Unused 2D sag/intersect methods on the advanced surface models; the
  engine's exact surfaces in `raytrace.py` were always the ones traced.
- BOM cost estimates (no published prices), fabricated GRIN materials,
  numeric "reference" prescriptions in the AI verifier.

## [0.2.0] - 2024-09-02

### Added
- **321 optical materials** from Schott, Ohara, Hoya, CDGM
- **Enhanced material properties**: thermal, mechanical, transmission, cost
- **Desktop app**: Electron wrapper for one-click launch
- **Launcher scripts**: Linux/Mac (launch.sh), Windows (launch.bat, launch.ps1)
- **Troubleshoot script**: Automated diagnostics
- **Ghost reflection analysis**: Identify problematic surface pairs
- **Stray light path analysis**: Non-image-forming ray paths
- **Point Source Transmittance (PST)**: Stray light rejection
- **Narcissus analysis**: IR system cold return
- **High-yield optimization**: Nominal + tolerance sensitivity
- **Pareto optimization**: Multi-objective trade-offs
- **Sensitivity analysis**: Tornado analysis and ranking
- **Compensator support**: Focus shift, air space adjustment
- **ZMX import/export**: Zemax file compatibility
- **Code V sequence import/export**
- **SVG lens drawings**
- **ISO 10110 optical drawings**
- **Bill of Materials (BOM)** with cost estimates
- **Sag tables**
- **Engineering reports**: HTML/Markdown
- **AI Copilot**: Explain, suggest, verify, NL-to-prescription
- **Dark mode**
- **Keyboard shortcuts**
- **Undo/Redo** (50 states)
- **Interactive 2D layout**: Drag-to-edit
- **320+ tests**: Comprehensive test coverage
- **CI/CD pipeline**: GitHub Actions

### Changed
- Expanded from ~40 to 321 materials
- Optimized performance
- Improved error handling
- Enhanced documentation

### Fixed
- Infinity focal length now allowed (flat surfaces)
- Improved numerical stability
- Better input validation

## [0.1.0] - 2024-08-01

### Added
- Initial release
- Basic ray tracing
- Optical analysis
- Optimization
- Tolerance analysis
- SQLite persistence
- REST API
- React frontend
