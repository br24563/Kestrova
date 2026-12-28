# Roadmap: Kestrova 1.0 and beyond

Kestrova's goal is professional-tier sequential design of imaging lenses:
camera, microscope, telescope and machine-vision optics. This roadmap
sets out what 1.0 means, the work that gets there, and what comes after.

**Basis.** The decisions below were settled in December 2026 after the
research in [PROFESSIONAL_TIER_RESEARCH.md](PROFESSIONAL_TIER_RESEARCH.md),
which holds the evidence: Kestrova's code, CODE V and OpticStudio
documentation, and the open-source peers. Decisions 14 to 19, the
gate's reading and the order of the remaining work were settled on
19 December 2026, after Phase A's items were merged, from
[NEXT_STEPS_RESEARCH.md](NEXT_STEPS_RESEARCH.md). On 24 December 2026,
after 0.7.0, a comparison with other current programs changed the order of
Phase B, moved the standard plots and irregularity tolerances into 1.0, and
put starting points first after it (Decisions 5, 6 and 19). Where this
roadmap and either report differ, this roadmap is current.

## Decisions

| #   | Decision               | Choice                                                                                                                                                                                                                                                                                                                                                          |
| --- | ---------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1   | Users                  | Imaging-lens designers first. Illumination, AR/HUD and stray light are out of scope for now.                                                                                                                                                                                                                                                                    |
| 2   | Model                  | Free and open source (Apache-2.0), community-supported. Enough code signing that Windows and macOS do not warn on install. No paid tier until users ask for one.                                                                                                                                                                                                |
| 3   | CODE V                 | Not used for Kestrova development: no CODE V reference data, sample files, sample pass counts or CODE V sessions for Kestrova work. See [CODE V and validation](#code-v-and-validation).                                                                                                                                                                        |
| 4   | Validation             | Independent references anyone can rerun: closed forms, ray-optics and Optiland, and about 25 published designs. Thresholds in [Phase A](#phase-a-trust).                                                                                                                                                                                                        |
| 5   | Order                  | Trust before features. Phase B starts once Phase A's gate passes; B1's aperture and glasses were done alongside the gate's last fix.                                                                                                                                                                                                                            |
| 6   | 1.0                    | 1.0 is Phase A plus Phase B plus the release criteria in [Product](#in-parallel-product). Releases stay 0.x until then: 0.6.0 once infinite-object ray aiming is fixed, 0.7.0 for Phase A's gate, which passes in full with 0.7.1. 1.0 includes the standard plots and irregularity tolerances, now in Phase B; the rest of Phase C comes after it.             |
| 7   | Non-sequential         | Out of scope. `nsc/` and `nonsequential.py` move to an archive tag.                                                                                                                                                                                                                                                                                             |
| 8   | Project file           | A documented, versioned project format with automatic upgrades.                                                                                                                                                                                                                                                                                                 |
| 9   | Lens files             | `.seq` reads and writes, tested on Kestrova-written and public-domain lenses. `.zmx` reading is first-class; writing is best effort and lists what it cannot carry. No `.zos`. One writer per format.                                                                                                                                                           |
| 10  | Platforms              | Windows and macOS on Apple Silicon first-class; Linux built in CI and community-supported; Intel Macs unsupported, with a warning that the compiled trace is missing.                                                                                                                                                                                           |
| 11  | Merit-function targets | Added when real designs need them, not to match OpticStudio's count.                                                                                                                                                                                                                                                                                            |
| 12  | Derivatives            | Profile before rewriting. Parallel finite differences first; analytic derivatives only if derivatives dominate.                                                                                                                                                                                                                                                 |
| 13  | Records                | Decisions live here, in root-level docs. No separate ADR folder.                                                                                                                                                                                                                                                                                                |
| 14  | Known differences      | A miss counts as a known, explained difference only when its cause lies outside Kestrova, for example a reference program that cannot read the file. A Kestrova bug with a known fix is fixed before the gate passes.                                                                                                                                           |
| 15  | Reference programs     | Where Kestrova and a reference program define a quantity differently, the reference is set up to compute Kestrova's definition; Kestrova changes only where its own definition is nonstandard. A version pin is raised only in its own commit, with the results regenerated, the diff reviewed like a snapshot change and the reason recorded in VALIDATION.md. |
| 16  | Signing                | An Apple Developer ID on an individual account, paid by the maintainer, so the publisher shown is the maintainer's name until a legal entity exists. Windows signing through SignPath Foundation's free signing for open-source projects, with a paid Azure signing service as the fallback.                                                                    |
| 17  | User-defined targets   | B2's Python targets run in the optimizer's own process. A project file that carries targets asks once before running them, as documents ask before running macros.                                                                                                                                                                                              |
| 18  | Engine API             | Before 1.0, `surfaces.py`, `mechanical.py` and `glass_optimization.py` are removed and `OpticalSystem` is no longer exported, so it can be retired later without breaking the public API.                                                                                                                                                                       |
| 19  | Feedback               | GitHub Discussions, linked from README.md and the app's Help menu. Phase C starts with starting points and is otherwise ordered by what users ask for there.                                                                                                                                                                                                    |

## Where Kestrova stands

As of version 0.7.1 (December 2026). Details and citations are in the research reports.

| Area            | Kestrova today                                                                                                                                                               | Professional tools add                                                                                 | Gap    |
| --------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------ | ------ |
| Lens data       | Solves, pickups, zoom table, aperture by pupil, F-number or NA, field table with vignetting, 11 surface types, coordinate breaks, tilted surfaces, axis bent at a mirror, fields below 180 degrees | Real image height fields | Small |
| Ray trace       | Exact 3D with ray aiming; compiled kernel for every surface type                                                                                                             | Compiled throughout                                                                                    | Small  |
| Optimization    | Damped least squares with exact constraints; 31 property kinds, with rays at any surface, MTF and Zernike terms; finite-difference derivatives                               | User-defined targets                                                                                   | Large  |
| Global search   | Sobol multi-start                                                                                                                                                            | Dedicated global searches                                                                              | Large  |
| Tolerancing     | Wavefront-differential method, 15 types, RMS wavefront, MTF or any merit target, yield, all zoom positions together, cross terms                                                      | More tolerance types                                                                                   | Large  |
| Image analysis  | FFT and Hopkins MTF, PSF, line spread, encircled energy, through-focus, field plots, distortion grid, footprint, Seidel                                                                                        | Full-field maps, fifth order                                  | Medium |
| Physical optics | Polarization trace, coatings, paraxial Gaussian beam, scalar PSF, Huygens PSF and MTF                                                                                                             | Vector PSF, beam propagation, fiber coupling                                               | Large  |
| Manufacturing   | ISO 10110 drawings, STEP/IGES, report                                                                                                                                        | Test-plate fitting, cost, weight, cam curves, interferogram data                                       | Medium |
| Interchange     | `.seq` reads and writes about 35 commands and the zoom table at full precision, private (PRV) glasses included; `.zmx` read first-class, written for configuration 1 only | Wider `.seq` and `.zmx` coverage                                                                       | Medium |
| Project files   | Versioned JSON with a written schema and automatic upgrades (PROJECT_FORMAT.md)                                                                                              | Versioned, documented formats                                                                          | None   |
| Validation      | Closed forms, ray-optics and Optiland on every corpus lens (first order and d-line rays; colour, OPD and MTF with Optiland), stated values from 18 patents, regression snapshots (VALIDATION.md)                | OPD, MTF and colour checked against independent programs                                              | Medium |

## Done: Phase 1, foundation (December 2026)

- Extend the compiled kernel to every surface type. **Done.**
- Retire the legacy modules and make `LensData` the only design model.
  **Done** for design work: the component editor and its panels, the
  old optimizer, tolerancer, component ghost analysis, batch, report and
  standards modules, and the unused AI endpoints are gone; the AI
  assistant, optimizer and tolerancer all work on lens data. The last
  three unused modules, `surfaces.py`, `mechanical.py` and
  `glass_optimization.py`, are removed as well (Decision 18), and
  `OpticalSystem` is no longer public.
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
After the start-plane fix and with compiled aiming and a parallel trace
that uses every core, it takes 4.3 s on a laptop (Core i7-1255U, December
2026; TESTING.md has the timings and their conditions). The desktop has not
been timed again.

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
  as `611.572`; private catalogues followed in B1) and aperture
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
  The Odd Asphere's `PARM n` is the coefficient of r^n, as Kestrova
  writes it: Optiland 0.6.3's reader and OpticStudio's help agree
  (NEXT_STEPS_RESEARCH.md, R1). Test files are Kestrova-written or synthetic; OpticStudio's sample files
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
  (`tools/reference_programs.py`, `test_reference_programs`), and for
  OPD, diffraction MTF and every design wavelength against Optiland
  (`tools/reference_wavefront.py`, `test_reference_wavefront`).
  ray-optics
  cannot read Code V's odd polynomial or the two mirror systems' files.
  Found: Kestrova's ray aiming for an object at infinity, placed 1e6 m
  away, missed the stop target by up to about 1e-5 mm, so on 11 lenses
  its edge rays differed from both programs (which agree with each other
  to 1e-13 mm) by up to 4e-6 mm. Fixed (step 1): on those lenses,
  every ray all three programs trace now agrees to within 1e-6 mm.
  Separately, Kestrova did not trace 16 rays on 9 lens positions that both programs trace. Fixed
  (step 5). The two odd-asphere differences are not a disagreement over
  `PARM`: Kestrova's `.zmx` writer drops their r^9 and r^10 terms, so
  Optiland traced a different lens. Built with every term through
  Optiland's Python API, both lenses agree to within 1e-6 mm. On the
  fisheye, the eyepiece and US 7,684,127, both programs trace only 6 of
  18 rays. Where Optiland aims its own rays (step 8) it traces every ray
  of the last two. The fisheye's off-axis rays, up to 92.5 degrees, agree with
  both programs when they are given the rays themselves (B1).
- **A9. Published designs.** About 25 designs, mainly from expired
  patents, each with its source and any published performance data,
  entered by hand. They cover spheres, even and odd aspheres, zoom,
  mirrors, wide field and finite object. Decenters are validated in B1,
  where the off-axis three-mirror anastigmat joins the set. An agent
  proposes the
  list; the maintainer approves it. Textbook examples are a fallback,
  entered as numbers, never copied as files. Size M to L. Done
  (December 2026) for 23 designs (18 patents and the 5 samples), which
  meets "about 25" for Phase A; of the 12 approved, a Cassegrain's stated
  values contradict its own table and an off-axis three-mirror
  anastigmat had to wait for B1's decenter-and-return, with which it joined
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
computing the same quantity. Where no reference offers a quantity,
closed-form cases stand in: Monte Carlo yield is checked against closed
forms, and tolerance sensitivities against Optiland's sensitivity
analysis wherever the perturbation and compensator match (B3). A design
that misses a threshold is either fixed or listed as a known, explained
difference (Decision 14).

_Done when_ A7 to A9 pass the thresholds on every design in the set,
including OPD, diffraction MTF and colour against Optiland, and A10 is
published. Steps 1 to 9 below get there.

### Finishing Phase A

In this order. Each change that moves the regression snapshots is a
commit of its own, with the snapshot diff reviewed.

1. **Infinite-object ray aiming.** Done (December 2026). The rays already
   started just ahead of the first surface; what used the 1e6 m distance
   was aiming's convergence test, which now takes its round-off scale from
   where the rays start (`test_infinite_object_aiming`). On those
   lenses Kestrova agrees with ray-optics to 4e-11 mm or better and with
   Optiland to within 7e-7 mm; over the whole corpus, with ray-optics to
   7e-9 mm. It cleared 4 of the 24 strict expected failures:
   the other 17 aiming entries turned out to have a different cause, the
   rays Kestrova does not trace (step 5).
2. **Release preparation.**
   - Bring the docs in line with the code: README.md's platform and
     validation lines and its description of this roadmap,
     ARCHITECTURE.md's "never checked against itself", the CI coverage
     comment and ratchet, and `io/lensfile.py`'s module docstring.
     Done (December 2026); the coverage gate is now 87%.
   - Intel Macs as Decision 10 says: keep building the x64 dmg, add the
     in-app warning that the compiled trace is missing, and list Intel
     in README.md as unsupported, with a slower trace. Done (December
     2026): `/api/health` reports `compiled_trace`, and the desktop app
     warns when it is false.
   - Dependabot: one combined PR for the backend and minor frontend
     updates, as in #59; Tailwind 4 and the other frontend majors in
     PRs of their own. Done (December 2026) for the backend and minor
     updates. NumPy 2.5.5 and SciPy 1.18.1 need Python 3.12, so their
     floors stay where they are and Python 3.11 stays supported; releases
     get them through the lock file. Left: jsdom 31, plugin-react 6,
     Tailwind 4 and typescript-eslint 8.
   - Release lock file: pip-tools generates `requirements-lock.txt`
     with hashes from `requirements.txt`, whose `>=` floors stay for
     development; `desktop.yml` installs from the lock file; pytest
     moves to the development requirements. Done (December 2026):
     compiled with Python 3.12, the desktop build's version; pytest and
     httpx are in `requirements-dev.txt` (DEVELOPMENT.md).
3. **Release 0.6.0**, with release notes that ask for feedback in
   GitHub Discussions (Decision 19). Published 21 December 2026.
   Left from Decision 19: the link in the app's Help menu, which the app does not have yet.
4. **Raise the Optiland pin** to its latest release (Decision 15).
   ray-optics stays at 0.9.12, its latest. Done (December 2026): Optiland
   0.7.0. No result moved by more than 4e-13 mm; Optiland now traces 5
   more rays of US 10,330,892, on which it alone differs, by up to
   1.4e-6 mm (VALIDATION.md).
5. **Reference fixes.**
   - Odd aspheres: done (December 2026). A `.zmx` file has no room for
     terms beyond r^8, so `tools/reference_programs.py` gives Optiland
     every coefficient through its Python API; both lenses now agree
     within 1e-6 mm and their expected failures are gone. Writing
     OpticStudio's Extended Odd Asphere stays a best-effort item (Phase
     C).
   - Done in `tools/reference_wavefront.py` (step 8), not yet in
     `tools/reference_programs.py`: Optiland aims its own rays in the ray
     comparison (`iterative`, or `robust` for wide fields), so Kestrova's aiming is checked by an
     independent aimer. ray-optics keeps the shared aiming.
   - The wide-field gap (A8): find why both programs trace only 6 of 18
     rays on the three wide-field lenses. Fix it if the cause is in
     Kestrova or the harness; list what needs B1 (fields of 90 degrees
     or more) under VALIDATION.md's "Not validated yet". Partly answered:
     where Optiland aims its own rays it traces all of them on the eyepiece
     and US 7,684,127, and they agree. It cannot aim the fisheye's two
     off-axis fields.
   - On us7280289-ex1 one ray differed from Optiland by 8.5e-7 mm with or
     without the odd terms. Measured again after step 1: 3.2e-11 mm.
   - Rays that travel backwards: done (December 2026). Where two surfaces
     cross inside the beam, as surfaces 3 and 4 of US 4,213,674 do, both
     traces now follow a ray back to the next surface. That alone sent one
     ray of US 4,787,724 135 mm astray: aiming had found a ray from
     another fold of the beam. Aiming now stays on the axis's side of every
     fold (`test_backwards_rays`, `test_aiming_branch`). It cleared 16 of
     the 19 strict expected failures. The other three are Optiland's alone:
     its default tolerance for where a ray meets a surface, up to 1.7e-6
     mm; with a tighter one it agrees.
6. **Colour.** Done (December 2026) with Optiland, at every wavelength a
   design uses, given Kestrova's index at each (`design.json`): rays
   agree within 1e-6 mm (`test_reference_wavefront`). ray-optics is
   compared at the d line only.
7. **Kestrova's own fixes**, before the comparisons that check them.
   **Done** (`test_pupil_scale`, `test_pupil_statistics`).
   - Off-axis MTF frequency scale: per field and per direction, from that
     field's real marginal rays, not from the on-axis NA for every field
     (`optics/pupil.py`). A 1 % scale error near half the cutoff costs
     about 0.006 MTF, more than the threshold.
   - One definition of RMS wavefront error, with piston and tilt
     removed, in the analyses and in the merit function. Raw OPD maps
     stay available. The two paths may sample differently; a test checks
     that their RMS values agree on the corpus.
8. **OPD and diffraction MTF against Optiland.** Done (December 2026),
   `test_reference_wavefront`; the numbers are in VALIDATION.md. It found
   the FFT MTF's interpolation error off axis (CHANGELOG.md).
   Optiland was set up to Kestrova's definitions (Decision 15): iterative aiming, the chief ray
   as reference, tilt kept, a uniform n by n pupil grid, and an MTF grid
   of 2n.
   - Off axis, Optiland's reference-sphere radius and its exit pupil
     (located at the primary wavelength only) differ from Kestrova's and
     have no setting. There the harness measures Optiland's per-ray path
     lengths and intercepts against Kestrova's reference sphere, and a
     closed-form test (a perfect lens, a plate's known focus shift)
     checks that sphere.
   - MTF: the modulus only, on fields along +y, one wavelength at a
     time. The polychromatic weighting gets a closed-form test (two
     wavelengths with known OTFs). Kestrova's sign for the OTF phase is
     documented, not compared.
9. **Record the gate's result here and release 0.7.0.** 0.7.0 was
   published on 24 December 2026 with all of the gate met but the backwards
   rays, which Decision 14 did not let count as known. They are fixed
   (step 5), so **the gate passes**. 0.7.1 carries the fix; it is prepared,
   not published: the `v0.7.1` tag publishes it. The gate's result:
   - Met: closed forms; all 42 values the patents state; first-order data
     and d-line rays against ray-optics and Optiland; and against Optiland,
     colour, OPD and diffraction MTF wherever they can be compared, with
     worst differences of 2e-9 mm, 7e-8 waves and 3e-9 (VALIDATION.md).
     Kestrova traces every ray that either program traces.
   - Known differences, all Optiland's: a few d-line rays on three lenses,
     by up to 1.7e-6 mm, from its default tolerance for where a ray meets a
     surface (step 5). With a tighter one it agrees.
   - Not compared: the MTF in 26 of 219 cases, because Optiland cannot aim
     the rays or gives no number. They include every off-axis field of the
     fisheye; its rays are checked without Optiland's aiming (B1).
   - Left in step 5, neither a known error in Kestrova: why the programs
     trace so few rays on three wide-field lenses in the d-line comparison,
     and Optiland's own aiming there.

## Phase B: everyday design

In this order:

1. B1's aperture and glasses: done, in 0.7.1.
2. B2 and B5 (0.8). B2 comes before B3 because tolerancing reuses its
   targets.
3. B3 (0.9).
4. 1.0, with the [Product](#in-parallel-product) items.

B4 is a check, made alongside.

- **B1. Lens setup.** Aperture by F-number, image NA and object NA, not
  only entrance pupil diameter: **done** (December 2026), checked against
  closed forms, Optiland and ray-optics (VALIDATION.md).
  Decenter-and-return and bend: **done** (December 2026), checked against
  coordinate breaks, closed forms, ray-optics and Optiland. The
  off-axis three-mirror anastigmat (US 4,265,510) is in the set and its rays
  agree with Optiland.
  Fields of 90 degrees or more: **done** (December 2026). The corpus fisheye
  is analysed at its stated 92.5 degrees; checked against closed forms, two
  values its patent states there, ray-optics and Optiland.
  Private glasses (PRV) defined in a `.seq` file are read, not rejected,
  and AGF catalogs can be imported: **done** (December 2026), checked
  against Optiland and ray-optics (VALIDATION.md).
- **B2. Merit-function targets.** Real-ray data at any surface (position,
  direction, angles), MTF at chosen frequencies and fields, and Zernike
  terms: **done** (December 2026), checked against closed forms and Optiland
  (VALIDATION.md). User-defined targets in Python, run as Decision 17 says:
  **done** (December 2026), checked against the built-in targets and a
  closed form. Further targets are added when real designs need them. The legacy modules go before B2 touches the
  merit code (Decision 18).
- **B5. Standard plots.** Footprint, line spread function and distortion
  grid, which reports are expected to show: **done** (December 2026),
  checked against Optiland and closed forms (VALIDATION.md). On the way
  the MTF gained lateral colour and the PSF was turned the right way up.
  Left: a line spread by diffraction for images over about 300 fringes
  wide, which are drawn from rays.
- **B3. Tolerancing.** Any B2 merit target as the performance measure
  beside RMS wavefront, MTF first, with the yield: **done** (December 2026),
  checked against Optiland and closed forms (VALIDATION.md). All zoom
  positions in one run, with one physical error applied to every position
  and the focus set once or at each: **done** (December 2026), checked
  against closed forms and Optiland. Cross terms between tolerances, of all
  pairs without tracing them: **done** (December 2026), checked against closed
  forms, Optiland and the exact Monte Carlo run. Surface irregularity,
  astigmatic and rotationally symmetric: **done** (December 2026), checked
  against closed forms, Optiland and exact builds.
  Sensitivities are checked against Optiland where the perturbation and
  compensator match, and yield against closed forms. Tilt and decenter
  compensators, of elements, mirrors and the image, were not required for
  1.0: **done** (December 2026), checked against closed forms, a direct
  search on traced lenses and Optiland. More tolerance types wait for
  Phase C.
- **B4. Speed: now a check.** The 19-surface aspheric lens was to optimize
  in 10 s or less (from 43 s) on the reference machine (an 8-core desktop,
  its CPU recorded in TESTING.md), with parallel results identical to
  serial ones bit for bit.
  Serial and parallel results are identical: **done** (December 2026), for
  optimization, global search and tolerancing (TESTING.md). CI checks it, and
  no timings, since its runners' vary.
  The lens takes 4.4 s on a laptop (Core i7-1255U). **Open:** time the desktop,
  with nothing else running, by `python -m tools.benchmark_optimize` from
  `backend/` ("compiled"), and record it and the CPU in TESTING.md.
  **Open:** tolerancing an MTF is slow, 2 to 13 minutes on that lens and
  laptop, and an MTF target makes an evaluation 20 times as long. Neither is a
  matter of derivatives (Decision 12). In tolerancing a third to 60 % of the
  time goes into the estimate for 20,000 random builds. It works out each
  build's wavefront polynomials and from them the phases at up to 9,216 points
  of the pupil; tabulating the phases that each error adds, once, would leave
  one smaller product of the two. In optimization nearly half goes into the
  overlap integral of the MTF and a third into tracing rays (TESTING.md).

_Done when_ each item is validated against the Phase A references or a
closed form. Phase A plus Phase B is 1.0.

## After 1.0: Phase C, breadth

Starting points come first, unless users say otherwise. The rest is ordered
by what they ask for in GitHub Discussions (Decision 19).

- **Starting points.** A first lens from a specification (F-number, field,
  focal length), which is then optimized in Kestrova. The candidate is
  protolens (MIT) as an optional add-on, not a model trained here. It needs
  PyTorch and a model download, and gives spherical lenses for visible
  light only.
- **Global optimization.** Replace multi-start with an escape-function
  or saddle-point search; an advisor for where to place aspheres.
  Benchmark against published problems such as the monochromatic
  quartet.
- **Physical optics.** Huygens PSF and MTF, on tilted and curved image
  surfaces too: **done** (December 2026), checked against closed forms and
  Optiland (VALIDATION.md). Left: either as a merit target or a tolerance
  metric, and images over about a hundred Airy radii wide.
  Then vector PSF with apodization from coatings and polarization,
  diffraction beam propagation through the real lens, and fiber coupling
  from the traced wavefront.
- **Tolerancing breadth.** Wedge, conic and asphere terms,
  index homogeneity; distortion and boresight metrics; fiber coupling,
  polarization loss and Zernike-based tolerancing.
- **Analyses.** Zernike fit across the field, fifth-order aberrations;
  port `wavefront.py` to lens data.
- **Surfaces and materials.** Anamorphic and biconic surfaces,
  reflective and linear gratings, Fresnel and user-defined surfaces; GRIN
  and birefringent materials in the prescription; more vendors.
- **Lens files.** `.zmx` multi-configuration and more surface types;
  terms beyond r^8 (OpticStudio's Extended Odd Asphere).
- **Manufacturing.** Test-plate fitting, weight and cost, cam curves for
  zoom lenses, measured interferogram maps, as-built Monte Carlo output
  files.

Each new surface type or analysis needs a closed-form or published
check, as ARCHITECTURE.md requires.

## In parallel: product

Required for 1.0:

- **Signing.** Enough code signing that Windows and macOS installers
  install without an unknown-publisher warning (Decision 16).
- **Platforms.** A Linux build in CI. The Intel Mac warning comes
  earlier, before 0.6.0 (Finishing Phase A, step 2).
- **Reproducible builds.** Pinned dependency locks for release builds,
  so results do not move with an upgrade of NumPy, SciPy or Numba. The
  lock file comes before 0.6.0 (step 2).
- **Event loop.** Move CPU-bound work in async endpoints off the event
  loop.
- **Engine API.** Remove the legacy modules and stop exporting
  `OpticalSystem` (Decision 18): **done** (December 2026). The public
  functions take lens data; the component model stays inside the engine
  and the HTTP API ([ARCHITECTURE.md](./ARCHITECTURE.md#the-public-python-api)).

Not required for 1.0:

- **Code quality.** Fuller flake8 and stricter mypy on `optics/`.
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
