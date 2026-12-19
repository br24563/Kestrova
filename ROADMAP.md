# Roadmap: Kestrova 1.0 and beyond

Kestrova's goal is professional-tier sequential design of imaging lenses:
camera, microscope, telescope and machine-vision optics. This roadmap
sets out what 1.0 means, the work that gets there, and what comes after.

**Basis.** The decisions below were settled in December 2026 after the
research in [PROFESSIONAL_TIER_RESEARCH.md](PROFESSIONAL_TIER_RESEARCH.md),
which holds the evidence: Kestrova's code, CODE V and OpticStudio
documentation, and the open-source peers. Where this roadmap and that
report differ, this roadmap is current.

## Decisions

| #   | Decision               | Choice                                                                                                                                                                                                |
| --- | ---------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1   | Users                  | Imaging-lens designers first. Illumination, AR/HUD and stray light are out of scope for now.                                                                                                          |
| 2   | Model                  | Free and open source (Apache-2.0), community-supported. Enough code signing that Windows and macOS do not warn on install. No paid tier until users ask for one.                                      |
| 3   | CODE V                 | Not used for Kestrova development: no CODE V reference data, sample files, sample pass counts or CODE V sessions for Kestrova work. See [CODE V and validation](#code-v-and-validation).              |
| 4   | Validation             | Independent references anyone can rerun: closed forms, ray-optics and Optiland, and about 25 published designs. Thresholds in [Phase A](#phase-a-trust).                                              |
| 5   | Order                  | Trust before features. Phase B starts once Phase A's gate passes.                                                                                                                                     |
| 6   | 1.0                    | 1.0 is Phase A plus Phase B. Releases stay 0.x until then. Phase C breadth comes after 1.0.                                                                                                           |
| 7   | Non-sequential         | Out of scope. `nsc/` and `nonsequential.py` move to an archive tag.                                                                                                                                   |
| 8   | Project file           | A documented, versioned project format with automatic upgrades.                                                                                                                                       |
| 9   | Lens files             | `.seq` reads and writes, tested on Kestrova-written and public-domain lenses. `.zmx` reading is first-class; writing is best effort and lists what it cannot carry. No `.zos`. One writer per format. |
| 10  | Platforms              | Windows and macOS on Apple Silicon first-class; Linux built in CI and community-supported; Intel Macs unsupported, with a warning that the compiled trace is missing.                                 |
| 11  | Merit-function targets | Added when real designs need them, not to match OpticStudio's count.                                                                                                                                  |
| 12  | Derivatives            | Profile before rewriting. Parallel finite differences first; analytic derivatives only if derivatives dominate.                                                                                       |
| 13  | Records                | Decisions live here, in root-level docs. No separate ADR folder.                                                                                                                                      |

## Where Kestrova stands

As of version 0.5.0 (December 2026). Details and citations are in the
research report.

| Area            | Kestrova today                                                                                                     | Professional tools add                                                                | Gap     |
| --------------- | ------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------- | ------- |
| Lens data       | Solves, pickups, zoom table, field table with vignetting, 11 surface types, coordinate breaks                      | F-number and NA apertures, fields of 90 degrees or more, decenter-and-return and bend | Medium  |
| Ray trace       | Exact 3D with ray aiming; compiled kernel for every surface type                                                   | Compiled throughout                                                                   | Small   |
| Optimization    | Damped least squares with exact constraints; 19 property kinds; finite-difference derivatives                      | Ray data at any surface, MTF, Zernike and user-defined targets                        | Large   |
| Global search   | Sobol multi-start                                                                                                  | Dedicated global searches                                                             | Large   |
| Tolerancing     | Wavefront-differential method, 13 types, RMS wavefront only, no cross terms, one configuration                     | Cross terms, MTF and other metrics, all zoom positions, more tolerance types          | Large   |
| Image analysis  | FFT and Hopkins MTF, PSF, encircled energy, through-focus, field plots, Seidel                                     | Line spread, footprint, distortion grid, full-field maps, fifth order                 | Medium  |
| Physical optics | Polarization trace, coatings, paraxial Gaussian beam, scalar PSF                                                   | Huygens and vector PSF, beam propagation, fiber coupling                              | Large   |
| Manufacturing   | ISO 10110 drawings, STEP/IGES, report                                                                              | Test-plate fitting, cost, weight, cam curves, interferogram data                      | Medium  |
| Interchange     | `.seq` reads and writes about 35 commands and the zoom table at full precision; `.zmx` writes configuration 1 only | Wider `.seq` and `.zmx` coverage                                                      | Medium  |
| Project files   | Lens JSON in SQLite with no format version                                                                         | Versioned, documented formats                                                         | Small   |
| Validation      | Closed forms, ray-optics on one triplet, patent-stated values for eight patents, regression snapshots              | Results checked against independent references across many designs                    | Largest |

## Done: Phase 1, foundation (December 2026)

- Extend the compiled kernel to every surface type. **Done.**
- Retire the legacy modules and make `LensData` the only design model.
  **Done** for design work: the component editor and its panels, the
  old optimizer, tolerancer, component ghost analysis, batch, report and
  standards modules, and the unused AI endpoints are gone; the AI
  assistant, optimizer and tolerancer all work on lens data. Left:
  `surfaces.py`, `mechanical.py` and `glass_optimization.py` are used
  only by their own tests, but `optics/__init__.py` exports their names,
  so removing them changes the public engine API.
- Save projects as lens data. **Done:** projects keep the lens with its
  variables, solves, pickups, constraints and merit function.
- Add a licence. **Done:** Apache-2.0 (LICENSE, NOTICE).
- Build a regression corpus with stored first-order, exact-ray and MTF
  results. **Done:** eight patent examples (telephoto, Gauss, fisheye,
  two wide-angles, an eight-element 19-surface aspheric camera lens, a
  five-times zoom at three positions, a Mangin-mirror catadioptric)
  checked against their stated values, and five reference samples, all
  with frozen snapshots that CI checks on four platforms.
- `.seq` files carry the zoom table, odd aspheres and every number at
  full precision, and every corpus lens round-trips with no warnings
  (`test_corpus_lensfiles`).

`python -m tools.benchmark_optimize` optimizes the 19-surface aspheric
lens (16 radii, focal length held) in 43 s with the compiled trace,
against 7.6 hours with the NumPy trace (Windows desktop, December 2026).

## Phase A: trust

Phase A's gate is that Kestrova's results agree with independent
references, to the thresholds below, across a fixed set of designs.
Most of the work is building those references; the rest clears up what
would make a professional distrust the program.

### Clean-up

- **A1. Docs that claim too much.** Done (December 2026). Correct README.md's "open and save"
  wording for `.seq` and `.zmx` and its wording on what results are
  checked against, and TESTING.md's coverage figure (86% against CI's
  80.6%). State what is true today. Size S.
- **A2. Archive non-sequential.** Done (December 2026). Tag the current state, then remove
  `nsc/`, `nonsequential.py` and any endpoint or UI that exposes them.
  Size S.
- **A3. Versioned project format.** Done (December 2026). JSON with a `format_version` field
  and a written schema, upgraded automatically on open, with a test per
  version step. Size S to M.
- **A4. One writer per format.** Done (December 2026). Retire the legacy `io.codev` and
  `io.zemax` writers and route `/api/export` through `io.lensfile`.
  Size S.

### Lens files

- **A5. `.seq` reading.** Done (December 2026): Code V's material
  names (SPECIAL materials, lead-free successor glasses, glass codes such
  as `611.572`, private catalogues rejected with a message) and aperture
  qualifiers (`CIR [Sk] OBS` read and written as the central obscuration;
  `CIR EDG` and other qualifiers listed in the warnings, since Kestrova
  has no edge aperture). Tests use hand-written snippets and
  Kestrova-written files, never CODE V's samples. Size M.
- **A6. `.zmx` reading, first-class.** Done (December 2026): every
  corpus lens goes through a `.zmx` file in `test_corpus_lensfiles`, and
  the reader follows the layouts of a file OpticStudio 2025 saved (UTF-16,
  FTYP counts, DIAM's automatic/fixed flag, CLAP/FLAP apertures). Left
  until there is an OpticStudio file to check the syntax against:
  multi-configuration rows (zoom), thickness solves and odd-asphere terms
  beyond r^8, which are written as values or left out with a warning.
  Test files are Kestrova-written or synthetic; OpticStudio's sample files
  are not used (their licence has not been checked). Size M.

### References

- **A7. Closed forms.** Done (December 2026): Welford's thin-lens Seidel
  sums over bending and conjugates, a plate's exact real-ray focus shift
  and Seidel sums, and an ellipsoidal mirror imaging focus to focus
  (`test_closed_forms`), beside the existing layer. Size S to M.
- **A8. Open-source cross-checks.** A committed script runs ray-optics
  (BSD-3-Clause) and Optiland (MIT) on Kestrova's own lens files and
  writes their results, with each tool's version, into the repository.
  CI compares Kestrova with those stored numbers without installing
  either program. No third-party lens or sample files are copied in.
  Size M. Done for first-order values and real rays at the d line
  (`tools/reference_programs.py`, `test_reference_programs`). Left: OPD
  and diffraction MTF against Optiland, and other wavelengths (each
  program models dispersion from nd and V its own way). ray-optics
  cannot read Code V's odd polynomial or the two mirror systems' files.
  Found: Kestrova's ray aiming for an object at infinity, placed 1e6 m
  away, misses the stop target by up to about 1e-5 mm, so on 11 lenses
  its edge rays differ from both programs (which agree with each other to
  1e-13 mm) by up to 4e-6 mm, and a few rays do not converge. Fix: start
  those rays near the first surface. Also open: Kestrova and Optiland
  disagree on the Zemax odd asphere's parameters (A6).
- **A9. Published designs.** About 25 designs, mainly from expired
  patents, each with its source and any published performance data,
  entered by hand. They cover spheres, even and odd aspheres, decenters,
  zoom, mirrors, wide field and finite object. An agent proposes the
  list; the maintainer approves it. Textbook examples are a fallback,
  entered as numbers, never copied as files. Size M to L. Done
  (December 2026) for 23 designs (18 patents and the 5 samples); of the
  12 approved, a Cassegrain's stated values contradict its own table and
  an off-axis three-mirror anastigmat needs B1's decenter-and-return
  (`tests/corpus/CANDIDATES.md`).
- **A10. Validation report.** Done (December 2026): VALIDATION.md,
  generated by `python -m tools.validation_report` from the data the
  tests check. Size S.

### Thresholds

| Quantity                            | Agreement required                       |
| ----------------------------------- | ---------------------------------------- |
| First-order data (EFL, BFL, pupils) | 1e-8 relative                            |
| Real-ray intercepts                 | 1e-6 mm                                  |
| OPD                                 | 1e-4 waves                               |
| Diffraction MTF                     | 0.005 absolute, at the same sampling     |
| Tolerance sensitivities             | 5% relative                              |
| Monte Carlo yield                   | Within the statistical spread of the run |

These apply where the reference is exact or is an independent program
computing the same quantity. Where no reference offers a quantity
(tolerancing, for example), closed-form cases stand in. A design that
misses a threshold is either fixed or listed as a known, explained
difference.

_Done when_ A7 to A9 pass the thresholds on every design in the set and
A10 is published. Open: the OPD and MTF thresholds have no program
reference yet (A8, left).

## Phase B: everyday design

In this order. Setup items that the Phase A designs need may move into
Phase A.

- **B1. Lens setup.** Aperture by F-number, image NA and object NA, not
  only entrance pupil diameter. Fields of 90 degrees or more: angle
  fields are direction tangents, which end at 90 degrees, so the corpus
  fisheye (92.5 degrees) is analysed only to 89; fisheyes need fields
  given as direction cosines or the angle itself through first-order
  data, field definitions and ray aiming. Decenter-and-return and bend.
- **B2. Merit-function targets.** Real-ray data at any surface (heights,
  angles, clearances, edge thickness); user-defined targets written in
  Kestrova's Python scripting; MTF at chosen frequencies and fields;
  Zernike terms. Further targets are added when real designs need them.
- **B3. Tolerancing.** Cross terms between tolerances; MTF as a
  performance measure beside RMS wavefront; all zoom positions in one
  run.
- **B4. Speed.** Profile optimization on the Phase A designs.
  Parallelize the finite-difference evaluations first. Move to analytic
  or automatic derivatives only if the profile shows derivatives
  dominate.

_Done when_ each item is validated against the Phase A references or a
closed form. Phase A plus Phase B is 1.0.

## After 1.0: Phase C, breadth

Ordered by what users ask for.

- **Global optimization.** Replace multi-start with an escape-function
  or saddle-point search; an advisor for where to place aspheres.
  Benchmark against published problems such as the monochromatic
  quartet.
- **Physical optics.** Huygens PSF (including tilted image surfaces),
  then vector PSF with apodization from coatings and polarization,
  diffraction beam propagation through the real lens, and fiber coupling
  from the traced wavefront.
- **Tolerancing breadth.** Irregularity, wedge, conic and asphere terms,
  index homogeneity; distortion and boresight metrics; fiber coupling,
  polarization loss and Zernike-based tolerancing.
- **Analyses.** Footprint, line spread function, distortion grid,
  Zernike fit across the field, fifth-order aberrations; port
  `wavefront.py` to lens data.
- **Surfaces and materials.** Anamorphic and biconic surfaces,
  reflective and linear gratings, Fresnel and user-defined surfaces; GRIN
  and birefringent materials in the prescription; private glass
  catalogues and more vendors.
- **Lens files.** `.zmx` multi-configuration and more surface types;
  terms beyond r^8.
- **Manufacturing.** Test-plate fitting, weight and cost, cam curves for
  zoom lenses, measured interferogram maps, as-built Monte Carlo output
  files.

Each new surface type or analysis needs a closed-form or published
check, as ARCHITECTURE.md requires.

## In parallel: product

- **Signing.** Enough code signing that Windows and macOS installers
  install without an unknown-publisher warning.
- **Platforms.** A Linux build in CI. On Intel Macs, warn that the
  compiled trace is missing.
- **Reproducible builds.** Pinned dependency locks for release builds,
  so results do not move with an upgrade of NumPy, SciPy or Numba.
- **Code quality.** Fuller flake8 and stricter mypy on `optics/`; move
  CPU-bound work in async endpoints off the event loop.
- **Later.** Auto-update and an accessibility audit of the Lens Data
  Editor.

## Out of scope

- Non-sequential ray tracing and stray-light analysis (archived; can
  return from the tag if users ask).
- OpticStudio's `.zos` format (no primary documentation found).
- Matching OpticStudio's operand count.
- A paid tier.

## CODE V and validation

Kestrova is not checked against CODE V. Keysight's Software End-User
License Agreement (5991-3402, May 2025), which governs CODE V, grants use
for internal business only (§3). §4.4 bars using the software to develop
a product whose principal purpose is to compete with it or perform the
same functions, and bars disclosing the results of any competitive
analysis of it. §4.5 bars redistributing any part of it, and §2 counts
its documentation and data as part of it. Kestrova does the same job,
so CODE V output, sample lenses and pass counts are not used in its
development. This changes only with written permission from Keysight.

Reading and writing `.seq`, the format users keep their designs in, is
unaffected: it is tested on Kestrova's own files and public-domain
designs.
