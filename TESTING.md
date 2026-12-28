# Testing Guide

## The rule

A validation test compares the engine with something it did not
compute:

- a closed form;
- a published design and its published results;
- vendor catalog data;
- another program's output.

When a test and the code disagree, find out which one is right before
changing either.

Some tests are consistency checks instead: they compare two parts of
the engine, so they catch regressions but prove nothing about accuracy.
Name them as such, never as validation. They are:

- the corpus's regression layer (below): frozen snapshots of the
  engine's own results, kept in their own file;
- FFT MTF against Hopkins MTF;
- the tolerancing's prediction, of the RMS wavefront or another metric,
  against its exact Monte Carlo run.

Independent validation across many designs is Phase A of
[ROADMAP.md](./ROADMAP.md).

## Size

| Suite | Tests | Where |
|-------|-------|-------|
| Backend (pytest) | about 1,500 | `backend/tests/`, one file per area |
| Frontend (Vitest) | about 170 | beside the components (`*.test.tsx`), plus `src/__tests__` and `src/*.test.ts` |

CI fails if the backend's coverage of `optics/` drops below 87%. It was
87% in December 2026 (`pytest --cov=optics` prints the current figure);
`pytest -q` prints the current count.

## Running

```bash
cd backend
pytest tests/ -q                                       # everything (several minutes)
pytest tests/ --cov=optics --cov-fail-under=87        # with the CI gate
pytest tests/test_reference_lenses.py -v              # one area
pytest tests/test_tolerancing.py -k inverse           # matching tests

cd ../frontend
npm test -- --run
```

The tolerancing, global-search, Monte Carlo and script-console tests
start worker processes or trace millions of rays. They make up most of
the backend run time.

## The regression corpus

`backend/tests/corpus/` holds published lenses with two layers of tests:

1. **Published values** (`test_corpus_published.py`, independent). Each
   `lenses/*.json` file is a patent example transcribed as printed (radii,
   spacings, nd and νd, aspheric terms), with the values the patent
   states: focal length, back focus, exit pupil, lens length. Glasses are
   model glasses with the printed index, so the first-order values are
   exact to the patent's rounding. Each check holds to half the stated
   value's last digit plus how far the rounding of the printed
   prescription can move it (computed by perturbing every printed radius,
   spacing and index by half its last digit). A mistyped value moves the
   focal length, so these checks also guard the transcription.
2. **Frozen snapshots** (`test_corpus_regression.py`, regression only).
   `snapshots/<id>.json` holds the engine's first-order data, real-ray
   image intercepts at every field and wavelength, per-field spot and
   distortion and polychromatic MTF, for every corpus lens and every
   reference sample. Any change beyond round-off fails. These prove the
   engine is unchanged, not that it is right.

After a change that is meant to move results, regenerate the snapshots
and review the diff:

```bash
cd backend
python -m tools.corpus_snapshot              # every lens
python -m tools.corpus_snapshot us6519097-ex1  # one lens
```

To add a lens, write its JSON file (see an existing one: `citation`,
`url`, `surfaces`, `stated`, and `notes` for every judgement made in
transcribing it), check that `test_corpus_published.py` passes, then
generate its snapshot. The format also takes:

- `"mirror": true` on a reflecting row (the medium carries on, so a
  Mangin mirror reflecting inside its glass is two rows of glass around
  a mirror row; spacings are negative between reflections);
- `"zoom"`: the position names, the spacings that move (keyed by row),
  and each position's entrance pupil and field. Each position gets its
  own snapshot (`<id>-<position>`), and a stated value can name one
  (`efl@tele`);
- `"object_distance_mm"` and `"object_height_mm"` for a finite object
  (object-height fields) instead of `"field_deg"`;
- `"index_at_nm"` and `"wavelengths_nm"` when the printed indices are at
  another line than d;
- `"group_efl:A-B"`, `"group_power_ratio:A-B"`, `"image_distance"`,
  `"petzval_sum_f"`, `"total_track_air"` and the other quantities listed
  in `tests.corpus.stated_quantity`;
- `"decenter_y"` and `"tilt_x_deg"` for a surface moved by itself, and
  `"break": true` for a coordinate break; `"unit_mm"` for a table scaled to
  a focal length of 1; `"fields_deg"` for a list of (x, y) fields; and
  `"pupil_xy"` for an elliptical beam.

One lens has no stated value to check, the off-axis US 4,265,510 (its patent
gives a focal length of 1 and an F-number, for mirrors used far off their
axis). Its transcription is guarded by `test_reference_tilts.py` instead: of
all the ways to read the table's lost columns, the one used gives clearly the
sharpest image.

`tests/corpus/CANDIDATES.md` lists the expired patents considered for
the corpus and why some were left out.

A value a patent prints that the engine does not reproduce, after the
transcription has been re-read verbatim, goes in `"stated_unmatched"`
with what the engine computes and a note on why. It is recorded, not
checked: a test only keeps the record current. It never belongs in
`"stated"` with a widened tolerance.

`test_corpus_lensfiles.py` writes every corpus lens and reference
sample to a Code V file (a zoom lens whole) and a Zemax file, reads it
back and checks each configuration against its snapshot, with no
warnings either way (a Zemax file may lose only what its test lists).

## Other programs

`test_reference_programs.py` compares Kestrova with ray-optics and
Optiland on every corpus lens and reference sample: first-order values to
1e-8 relative and real rays to 1e-6 mm, at the d line. The programs run
outside the test suite, in their own environment, and their results are
committed in `tests/references/programs`; regenerate them after changing
a corpus lens or the lens-file writers:

```bash
cd backend
python -m tools.reference_inputs                   # Kestrova's env
.venv-references/Scripts/python tools/reference_programs.py
.venv-references/Scripts/python tools/reference_wavefront.py
.venv-references/Scripts/python tools/reference_targets.py
.venv-references/Scripts/python tools/reference_plots.py
.venv-references/Scripts/python tools/reference_tolerances.py
```

Neither program takes a field of 90 degrees or more, so these comparisons keep
the corpus fisheye at 89 degrees (`WITHIN_90` in `tools/reference_inputs.py`).
`tools/reference_wide.py` gives both its rays up to 92.5 degrees, for
`test_reference_wide.py`.

`test_reference_wavefront.py` compares Kestrova with Optiland at every
wavelength and field of the same lenses: real rays to 1e-6 mm, optical
path difference to 1e-4 waves and the FFT MTF to 0.005. Its results are in
`tests/references/wavefront`. Both programs use Kestrova's indices, and
Optiland is set to Kestrova's reference sphere.

`test_reference_targets.py` compares the merit targets with Optiland on the
same lenses, from results of `tools/reference_targets.py` in
`tests/references/targets`: rays at every surface, Zernike terms and the
polychromatic MTF.

`test_reference_plots.py` compares the footprints on every surface, the
distortion grids and the line spreads of the same lenses with Optiland's
(`tests/references/plots`).

`test_reference_huygens.py` compares the Huygens PSF and MTF with Optiland's on
14 cases: slow and fast, on and off the axis, three wavelengths, tilted and
curved image surfaces and the three-mirror anastigmat
(`tests/references/huygens`, from `tools/reference_huygens.py`, which runs for
about half an hour). Where the two programs define the PSF differently a closed
form says which is right.

`test_reference_tolerances.py` compares the MTF of two lenses, and of a zoom
lens at three positions with the same errors at each, with manufacturing
errors one at a time and all at once with the focus free (for the zoom lens
at each position, and once for all). One error is also applied large enough to
take most of the zoom lens's MTF; the traced value and the quick estimate have
to agree within 1e-4 there too. For the cross terms each lens also has two
errors at once: the estimate for that build has to agree within 1e-4, and to
be at least ten times worse without them.
`tools/reference_tolerances.py` applies them to Optiland's own surfaces.
Irregularities are compared by themselves, on a triplet, the two mirrors of the
Hubble telescope and the zoom lens: each alone, and all in one build, traced
(1e-4) and estimated (2e-4). `--figures` works out only that part.
A triplet with all errors is also centred, by an element moved sideways, one
tilted and the image tilted: Optiland finds the settings by its own search
(1e-5 mm, 1e-6 rad), and the MTF is compared on both sides of the axis.
`--centring` works out only that part.

(see `tools/reference_programs.py` for setting up `.venv-references`).
A test fails when the committed inputs no longer match what Kestrova
writes, or when the results were computed from other inputs.

## Validation report

`python -m tools.validation_report` writes VALIDATION.md at the
repository root: every stated patent value and every reference-program
comparison with the numbers, the closed-form checks, and what is not
validated yet. Regenerate it with the corpus or the reference results,
and for each release.

`python -m tools.benchmark_optimize` times an optimization of the
corpus's long aspheric lens with the compiled and the NumPy traces, and
with `--targets` its cost with ray, Zernike and MTF targets in the merit.

## Timings

Measured on 27 and 28 December 2026 on a laptop: Core i7-1255U (10 cores, 12
threads), Windows 11, balanced power plan, on mains power, Python 3.14, NumPy
2.5, Numba 0.68. Other programs used 0.3 cores (median; at most 1.2). Such a
laptop runs up to twice as slow when other programs use two or three cores.
The lens is the 19-surface aspheric one (us10330892-ex1).

**Optimization**, 16 radii, 317 evaluations of the merit, medians of 12 runs in
three processes, "before" being 2566ab4, the last commit before the B2 and B3
work of late December:

| | Now | Before |
|---|---|---|
| All threads (the default) | 4.4 s | 4.4 s |
| One thread | 3.9 s | 3.9 s |
| The whole program with nothing compiled yet, which takes about 20 s | 27 s | 26 s |
| Without Numba (one run) | 285 s | 275 s |

On this laptop more threads do not help this lens: most of the time is spent
outside the trace. Both versions take the same steps to the same lens, bit for
bit.

With four targets added to the merit, an evaluation takes 14 ms with none, 24 ms
with ray targets, 22 ms with Zernike terms and 280 ms with MTF targets. An
optimization as long as the one above then takes about 90 s with MTF targets.
Of that, 45 % goes into the overlap integral of the pupils, 30 % into tracing
rays and 20 % into the FFT that replaces the integral where a wavefront is hard
to fit.

**Tolerancing** with the 97 default tolerances, cross terms, 20,000 estimated
builds, and up to six processes. "Before" is b972a09, without the change of the
matrix products described below. Means of two runs:

| | Now | Before |
|---|---|---|
| RMS wavefront | 39 s | 39 s |
| RMS wavefront, irregularity on every surface (133 tolerances) | 56 s | 65 s (one run) |
| RMS wavefront, an element decentered as a compensator | 98 s | 116 s (one run) |
| MTF at one field | 115 s | 153 s |
| MTF at one field, the same compensator | 195 s | 253 s |
| MTF at the worst of three fields | 213 s | 361 s |
| MTF at the worst field, the same compensator | 776 s | 1065 s (one run) |
| 100 traced builds, RMS wavefront | 18 s | 20 s (one run) |
| 100 traced builds, MTF at one field | 65 s | 72 s (one run) |

The rows marked "one run" were timed hours apart, and only the MTF ones among
them can have changed. Where the time goes, of the 213 s: half in evaluating the
estimate for 20,000 builds, a fifth in tracing the MTF at every limit, an eighth
in the cross terms. Of the 776 s, 60 % in the estimate: a compensator that
centres something adds fields.

**Huygens sum** on the axis at three wavelengths, medians of five runs: the MTF
takes about 4 s and the PSF 7 s (16 s for the MTF on one thread), with 80 MB of
memory. The MTF from the pupil takes 0.3 s. The most blurred image in the corpus
that it accepts takes about 30 s. The two outer fields of this lens are too
blurred for it.

To time another computer, close other programs, then from `backend/`:

```bash
python -m tools.benchmark_optimize            # "compiled" is the figure to compare
python -m tools.benchmark_optimize --targets
```

The first also times the NumPy trace, which takes about five minutes.

## The same results however the work is shared out

Serial and parallel runs give the same results bit for bit: Numba's threads
against its serial kernels, and any number of processes in tolerancing and
global search. `test_serial_parallel` checks it for five kinds of lens, and the
tolerancing files for each metric, cross terms, zoom positions, irregularity and
compensators. None of them sets `OPENBLAS_NUM_THREADS`: worker processes do
linear algebra on one thread, the main one on many, and the setting would hide
a difference between the two.

The number of threads the linear algebra library itself uses, which depends on
the computer, can change last digits. OpenBLAS rounds a matrix product
otherwise when it shares it among threads. What worker processes compute was
compared for 1, 2, 4 and 12 threads (850 comparisons on six lenses) and never
differs. The estimate for an MTF, which only the main process works out, did by
about 1e-8; its products are now done in blocks that OpenBLAS does not share.
Without cross terms a run is then the same on any number of threads. With them
about 2e-9 of an MTF and 1e-16 waves of an RMS wavefront remain, from the
eigenvectors (LAPACK) by which the cross terms are summed up in few wavefronts.

## What is validated, and against what

| Area | Reference | Tests |
|------|-----------|-------|
| Glass indices | SCHOTT data sheets; every vendor glass against its catalog nd; Malitson, Li and Tatian for crystals and IR materials | `test_materials`, `test_glass_catalog` |
| User glasses | Every AGF dispersion formula against Optiland; index tables against the catalog formulas they sample; dn/dT by hand; private catalogs written by Optiland and read by ray-optics | `test_user_glasses` |
| Project files | A frozen project of every format version still opens; the pupil and index that format 2's apertures and user glasses give, against closed forms; the files of released formats do not change (consistency) | `test_project_format` |
| First order and real rays | Published lenses: first-order data, paraxial rays, Seidel sums and exact rays through even and odd aspheres against ray-optics' printed output; designers' focal lengths; COMSOL's best focus; Hubble's focal length and aplanatism | `test_reference_lenses` |
| Lenses and surfaces | Lensmaker equation, thick-lens EFL and BFL, mirror sag h²/4R, paraboloid without spherical aberration, Snell's law and TIR | `test_scientific_validation`, `test_surfaces`, `test_rays` |
| Surface types | Closed-form sags (conic, Q-type with Gauss-Legendre normalisation, Zernike, XY, toroid), DOE grating equation | `test_surface_types` |
| Aberrations | Third-order aberrations against real rays at small aperture, Petzval sum from curvatures; ray fans, field curves, wavefront and Zernike terms of a spherical mirror in closed form | `test_seidel`, `test_high_order` |
| Diffraction | Airy radius, 83.8% encircled energy at the first dark ring, MTF 0.391 at half cutoff, the obscured-pupil MTF | `test_diffraction`, `test_mtf_analysis`, `test_image_quality` |
| Illumination | Exact off-axis irradiance of a disk | `test_scientific_validation`, `test_illumination` |
| Optimization | Constraints met exactly; a two-group zoom reaching the focal lengths of the closed form; global search returning both independently bracketed optima of an achromat's bending | `test_lens_optimize`, `test_merit`, `test_configurations`, `test_global_lens` |
| Tolerancing | The predicted distribution against exact Monte Carlo builds, also where the lens passes only part of the pupil | `test_tolerancing`, `test_tolerancing_vignetting` |
| Tolerancing other metrics | The MTF, sensitivity, yield and inverse limit of a defocused ideal lens in closed form; the MTF of perturbed lenses against Optiland (1e-4); the perturbed prescription, refocused by another search and evaluated directly; a focal length's derivative; builds that must fail counted from their errors; serial and parallel runs identical | `test_tolerance_metric`, `test_reference_tolerances` |
| Tolerancing cross terms | A sphere shifted and turned about its center, whose errors cancel, and a space in two parts, whose errors add up, in closed form; the focal length of two thin lenses; every pair of 15 errors on a triplet, and of others through mirrors and aspheres, against lenses traced with both; the MTF with two errors at once against Optiland (1e-4); the estimate against exact builds, better than without the terms; inverse limits on traced builds; serial and parallel runs identical | `test_tolerance_pairs`, `test_reference_tolerances` |
| Tolerancing zoom positions | Two ideal lenses with an error of their separation: the focus error at each position, the one focus best for all, the joint yield and the inverse limit in closed form; each position against a run on it alone, bit for bit; one focus for both positions against another search on the perturbed prescriptions; the MTF of a five-times zoom with errors against Optiland (1e-4) | `test_tolerancing_zoom`, `test_reference_tolerances` |
| Tolerancing irregularity | Peak to valley, RMS and no power of both shapes; the wavefront of a plate at the stop, (n − 1) times the sag, and of a mirror, twice, in closed form; every type of surface by both tracers and Fermat's principle; the worst direction, inverse limits along every direction; the estimate against exact builds; zoom positions against runs on each alone; the MTF against Optiland (1e-4) | `test_irregularity`, `test_tolerance_pairs`, `test_reference_tolerances` |
| Tolerancing centring | A decentered sphere undone by a tilt about its center, the third-order coma of a decentered thin element and of two that cancel, a tilted image plane and a mirror by itself, in closed form; the settings of random builds, free and at their limits, against a direct search on traced lenses; two compensators that do the same, and one that does nothing; the fields on all sides; the estimate against exact builds for four metrics; zoom positions; serial and parallel runs identical; settings, wavefront and MTF against Optiland | `test_tolerance_centring`, `test_reference_tolerances` |
| Polarization and coatings | Fresnel equations, the quarter-wave AR layer, ideal mirror phases | `test_polarization_trace`, `test_coatings` |
| Tilted and decentered surfaces | The same system written with coordinate breaks, in rays, tolerancing, every analysis and both file formats; a fold mirror, a tilted plate, a sphere tilted about its center and an off-axis paraboloid in closed form; ray-optics and Optiland by their own API (1e-10 mm) | `test_tilted_surfaces`, `test_reference_tilts` |
| Fields of 90 degrees and more | A sphere met from up to 165 degrees and a mirror ball seen through a pinhole, up to 150, by plane geometry; a lens turned with its light gives the same rays; the fisheye's old fields in a table that goes to 92.5; every analysis finite; two values its patent states at 92.5 degrees; rays at 60 to 105 degrees against ray-optics and Optiland by their own API (1e-11 mm) | `test_wide_fields`, `test_reference_wide`, `test_wide_angle_aiming` |
| Environment and ghosts | The Edlén / Birch-Downs air index, a singlet's thermal focal shift, a plate's ghost focus 2t/n before the image | `test_environment_ghost_beam` |
| Gaussian beams | S. A. Self's thin-lens waist formulas | `test_environment_ghost_beam` |
| Aperture | F-number and NA against closed forms of an ideal lens, a single surface into glass and a telecentric object; held while optimizing and zooming; both file formats | `test_aperture_kinds` |
| Files | Code V and Zemax round trips keep the first-order values and Seidel sums; files in inches against hand conversion; every corpus lens through a Code V file against its snapshot, zoom lenses with their zoom table | `test_lensfile`, `test_corpus_lensfiles`, `test_configurations` |
| CAD | Element volumes against the closed form (cylinder plus spherical segments); STEP shells closed (every edge used once in each sense); IGES fixed-format records; when OpenCascade is installed, the files read back as valid solids with the right volumes | `test_cad_layout` |
| Drawings and reports | Edge thickness from the sphere sag, ISO 10110 CX/CC sense, tolerance codes | `test_scripting_reports` |
| Script console | Isolation, time limit, and refusal of non-loopback clients, Host headers and Origins | `test_scripting_reports` |
| Public Python API | The list of public names; no public call takes or returns the component model; the lens-data calls against the lensmaker's equation, the two-lens formulas and the engine's own values; every removed name names its replacement | `test_public_api` |
| Compiled trace | The Numba kernel, its ray aiming and the merit against the NumPy trace, ray by ray; serial and parallel runs identical, also of whole optimizations, global searches and tolerance runs | `test_fasttrace`, `test_fasttrace_parallel`, `test_serial_parallel`, `test_global_lens` |
| Image orientation, lateral colour | The PSF's centroid and the OTF's phase against where the rays land, both ways up; the polychromatic MTF of two colours a closed-form distance apart; the MTF against the transform of the PSF; the chief rays' colour offsets against Optiland | `test_image_orientation`, `test_reference_wavefront` |
| Huygens PSF and MTF | Closed forms: the focus of a paraboloid to NA 0.985 and of an ellipsoid between near points, annular, rectangular and elliptical pupils, defocus, tilted and curved image surfaces, a Fresnel number of 10; the pupil methods' MTF on every field of the corpus once their two approximations are put into the sum; Optiland's rays and summation kernel; the compiled sum against the plain formula and on any number of threads; the error estimate against the error | `test_huygens`, `test_reference_huygens` |
| Line spread | The Struve-function closed form of a perfect lens; its transform against the MTF, also on real lenses; the PSF summed across the line; two colours a known distance apart; the half circle of a defocused lens for the spread of rays | `test_line_spread`, `test_reference_plots` |
| Footprint | The circles of a perfect lens by similar triangles, the common area of beam and aperture, a tilted plane, a ball that rays miss or are totally reflected in; every ray accounted for | `test_footprint`, `test_reference_plots` |
| Distortion grid | None for a perfect lens, and tanθ/θ − 1 against f·θ; a tilted plate's displacements; the distortion curve's values on the grid | `test_distortion_grid`, `test_reference_plots` |
| Pupil integrals | RMS wavefront error and Strehl ratio over the round pupil, and the off-axis MTF frequency scale, against closed forms and finer sampling | `test_pupil_statistics`, `test_pupil_scale` |
| Merit system | Rays lost per corpus lens, and a merit that does not depend on where rays start or on apertures not known yet | `test_start_plane` |
| Server | Other requests answered while one calculates; invalid input answered with 400 and the reason | `test_api_concurrency`, `test_api_errors` |
| Ray aiming | Aimed rays, traced on their own, cross the real stop at the requested point: ordinary lenses, and the corpus fisheye and wide-angles out to 100 degrees | `test_fasttrace`, `test_wide_angle_aiming` |
| Patent lenses | Focal lengths, back focus, image distance, magnification, element and group focal lengths, Petzval sums, exit pupil and lens length stated in 18 expired patents (telephoto, Gauss, fisheye, wide-angles, retrofocus, Tessar, Cooke triplet, apochromat, telescope objective, microscope objective, eyepiece, F-theta, CRT projection with plastic aspheres, aspheric camera lenses, two zooms, a catadioptric) | `test_corpus_published` |
| Closed forms of prescriptions | Welford's thin-lens Seidel sums over bending and conjugates; a plate's exact real-ray focus shift and Seidel sums; an ellipsoidal mirror imaging focus to focus | `test_closed_forms` |
| Other programs | ray-optics and Optiland on every corpus lens and sample: first order to 1e-8, real rays to 1e-6 mm, at the d line | `test_reference_programs` |
| Colour, wavefront, MTF | Optiland on every corpus lens and sample, at every design wavelength and field: real rays to 1e-6 mm, optical path difference to 1e-4 waves, FFT MTF to 0.005 | `test_reference_wavefront` |
| Merit targets | Closed forms, the analyses, central differences, and optimizing to each target; Optiland for rays at every surface (1e-6 mm, 1e-8 rad), Zernike terms (1e-4 waves) and mono- and polychromatic MTF (0.005) | `test_merit_targets`, `test_reference_targets` |
| Python targets | The built-in targets, repeated to the last bit and optimized to the same lens; a spherical mirror's axis crossing in closed form. Consent: code that leaves a file behind when it runs, through every endpoint and search, from hostile projects and other sites' requests | `test_python_targets` |
| Desktop engine | User-data folder, the served interface, the free port and `KESTROVA_PORT` line, exiting when its input closes, the kernel cache folder | `test_desktop_backend`, `test_cad_layout` |

Robustness tests (`test_edge_cases`, `test_numerical_stability`,
`test_bug_finding`) cover:

- objects at infinity or at the focal point;
- extreme focal lengths;
- tiny perturbations;
- random inputs.

## Writing a test

- **Compare with an independent value**, and say where it comes from in
  the module docstring or the test name.
- **Use realistic values**, in SI units: focal lengths of 10–500 mm,
  visible wavelengths, catalog glasses.
- **Set tolerances from the reference.** A program's printed output
  supports 4–6 significant figures; a closed form supports much more.
  `pytest.approx(expected, rel=...)` states it.
- **Build lenses with `LensData`**, or start from a sample:
  `kestrova.sample("geiser-triplet")`.

```python
import math
import pytest
import kestrova as ks
from optics.lens_data import LensData, LensSurface
from optics.materials import refractive_index


def test_singlet_focal_length_matches_the_lensmaker_equation():
    r1, r2, t = 0.05, -0.08, 0.004
    lens = ks.Lens(
        LensData(
            surfaces=[
                LensSurface(radius=r1, thickness=t, material="N-BK7",
                            semi_diameter=0.01, is_stop=True),
                LensSurface(radius=r2, thickness=0.09, semi_diameter=0.01),
            ],
            field_angle=math.radians(2),
            wavelengths=[587.5618e-9],
        )
    )
    # first-order values are at the reference wavelength
    # (analysis_settings.wavelength, 550 nm unless set)
    n = refractive_index("N-BK7", lens.data.analysis_settings.wavelength)
    power = (n - 1) * (1 / r1 - 1 / r2 + (n - 1) * t / (n * r1 * r2))
    assert lens.efl == pytest.approx(1 / power, rel=1e-9)
```

## Continuous integration

The tests run on every push and pull request to `master`. See
[CI_CD.md](./CI_CD.md) for the platforms, the lint checks and the desktop
build's smoke test.

## References

- M. Born and E. Wolf, *Principles of Optics*, 7th ed.
- W. J. Smith, *Modern Optical Engineering*, 4th ed.
- W. T. Welford, *Aberrations of Optical Systems*
- S. A. Self, "Focusing of spherical Gaussian beams", *Appl. Opt.* 22,
  658 (1983)
- The SCHOTT, OHARA, HOYA and CDGM glass catalogs
