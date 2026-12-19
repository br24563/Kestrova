# Kestrova: what comes next after Phase A

> **Status.** A dated research note, kept as history like
> PROFESSIONAL_TIER_RESEARCH.md. The open questions in §5 were settled on
> 19 December 2026 and are recorded in [ROADMAP.md](ROADMAP.md)
> (Decisions 6 and 14 to 19, Finishing Phase A, Phase B). Where this
> note and ROADMAP.md differ, ROADMAP.md is current. §7 adds two checks
> made after the note was written.

Research note, 19 December 2026, written against `phase-a-validation` at
`33f9366`. That branch was merged into `master` as `6ef7d28` through PR #72
(https://github.com/br24563/Kestrova/pull/72). It asks what the project's
own plan says comes next, how far that plan has got, and what stands
between here and 1.0.

**Method.** I read the planning docs first (ROADMAP.md,
PROFESSIONAL_TIER_RESEARCH.md, VALIDATION.md, CHANGELOG.md, TESTING.md,
ARCHITECTURE.md, PROJECT_FORMAT.md, `backend/tests/corpus/CANDIDATES.md`),
then checked their claims against the code and tests, the git history and
GitHub (read only). I used external sources only where a roadmap item
depends on them: Optiland's source at tag v0.6.3 and OpticStudio's online
help. No CODE V output, sample or tool was used (ROADMAP.md:19, 255-265).
Claims marked _(inference)_ are reasoned out, not read. Line numbers are
for the files at `33f9366`.

---

## Summary

1. **The Phase A items are marked done, but Phase A's gate has not
   passed.** The gate says A7 to A9 must pass the thresholds on every
   design (ROADMAP.md:173-175). Today:
   - 24 comparisons with the reference programs are strict expected
     failures (`backend/tests/test_reference_programs.py:163-184`);
   - OPD and MTF have no program reference yet (ROADMAP.md:174-175);
   - colour is compared at the d line only (VALIDATION.md:149);
   - no decentered design is in the set (VALIDATION.md:151).
2. **21 of the 24 failures come from one cause, and the fix is known.**
   An object at infinity is placed 1e6 m away (`backend/optics/lens_data.py:71`).
   The aiming tolerance has a floor of 64 eps times that distance,
   about 1.4e-5 mm (`backend/optics/raytrace.py:1923-1926`). The fix was
   left out of PR #72 only because it moves every regression snapshot
   (PR #72 body).
3. **The odd-asphere failures are probably misdiagnosed.** The test
   blames Optiland for reading `PARM` differently
   (`test_reference_programs.py:150-155`). But Optiland 0.6.3 reads `PARM n`
   as the coefficient of r^n, as Kestrova writes it. What actually differs
   is the file: Kestrova's `.zmx` writer drops odd-asphere terms beyond r^8
   (`backend/optics/io/lensfile.py:1626-1629`), and both lenses have r^9 and
   r^10 terms. So Optiland traces a different lens (details below).
4. **What the plan says comes next is Phase B: B1 lens setup, B2 merit
   targets, B3 tolerancing, B4 speed, in that order** (ROADMAP.md:177-201).
   None of it has started in the code.
5. **Several docs now contradict the decisions or the code.** The main
   cases are README's Intel Mac support, ARCHITECTURE's "never checked
   against itself", ROADMAP's status table and the CI coverage comment.

---

## 1. Where things stand

### Phase A: planned against delivered

| Item                        | Plan (ROADMAP.md)                                                                                                             | Delivered                                                                                                                                                                             | Status                                                                                                                                                                           |
| --------------------------- | ----------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| A1 Docs that claim too much | Correct README's "open and save" and validation wording, and TESTING's coverage figure (:87-90)                               | `74fb055` edited README.md, TESTING.md and CHANGELOG.md                                                                                                                               | Done, but drift has come back since (§3)                                                                                                                                         |
| A2 Archive non-sequential   | Tag the code, then remove `nsc/`, `nonsequential.py` and their endpoints and UI (:91-93)                                      | `f9ff7f3` removed 2,925 lines; tag `archive/non-sequential` exists (`git tag`)                                                                                                        | Done                                                                                                                                                                             |
| A3 Versioned project format | `format_version`, a written schema, automatic upgrades, a test per step (:94-96)                                              | `eedc118`: PROJECT_FORMAT.md, `backend/optics/io/project.py`, the v1 schema, frozen examples for v0 and v1, `test_project_format.py`                                                  | Done                                                                                                                                                                             |
| A4 One writer per format    | Retire `io.codev` and `io.zemax`; route `/api/export` through `io.lensfile` (:97-99)                                          | `f5e14df` deleted `codev.py` and `zemax.py` (CHANGELOG.md:35-39)                                                                                                                      | Done                                                                                                                                                                             |
| A5 `.seq` reading           | Material names and aperture qualifiers (:103-109)                                                                             | `5b2ff24` (CHANGELOG.md:75-83)                                                                                                                                                        | Done. Private-catalogue (PRV) glasses are rejected, not read (CHANGELOG.md:79)                                                                                                   |
| A6 `.zmx` reading           | First-class reading (:110-118)                                                                                                | `5b2ff24`; every corpus lens goes through a `.zmx` file                                                                                                                               | Done for reading. Left, per the plan: multi-configuration rows, thickness solves, odd terms beyond r^8 (:114-117)                                                                |
| A7 Closed forms             | Welford thin lens, plate, ellipsoid (:122-125)                                                                                | `1c9faee`: `backend/tests/test_closed_forms.py` (254 lines)                                                                                                                           | Done                                                                                                                                                                             |
| A8 Open-source cross-checks | ray-optics and Optiland results committed with versions; CI compares (:126-141)                                               | `3fe0c11` plus three tolerance commits (`c44cbab`, `71de322`, `33f9366`)                                                                                                              | **Partial**: first order and real rays at the d line only. OPD, MTF and other wavelengths are left (:132-134). 24 strict expected failures                                       |
| A9 Published designs        | About 25 designs covering "spheres, even and odd aspheres, decenters, zoom, mirrors, wide field and finite object" (:142-147) | `425504c`: 23 designs (18 patents and 5 samples). Of the 12 approved candidates, 10 were added; US 5,471,346 contradicts its own table and US 4,265,510 needs B1 (CANDIDATES.md:3-15) | **Partial against its own coverage list**: no corpus lens has a decenter or tilt (a search of `tests/corpus/lenses/*.json` for decenter, tilt or coordinate break finds nothing) |
| A10 Validation report       | Generated report (:152-154)                                                                                                   | `1be6ac4`: VALIDATION.md written by `backend/tools/validation_report.py`                                                                                                              | Done                                                                                                                                                                             |

**The gate.** ROADMAP.md:173-175 reads "_Done when_ A7 to A9 pass the
thresholds on every design in the set and A10 is published", and notes
that OPD and MTF have no program reference yet. Measured against that:

- **Real rays.** 54 comparisons pass at 1e-6 mm, 24 fail for known
  reasons and 4 are skipped because ray-optics cannot read the file (PR #72
  body; VALIDATION.md:69-137). ROADMAP.md:169-171 lets a design that misses
  "be listed as a known, explained difference". Whether that clause covers
  a bug with a known fix is a question for the owner (Q1).
- **OPD and diffraction MTF.** No comparison with another program
  (VALIDATION.md:150).
- **Tolerance sensitivities (5 %) and Monte Carlo yield.** No program
  reference is planned. Closed forms stand in (ROADMAP.md:167-169).
- **Colour.** d line only (VALIDATION.md:149).
- **Published values.** 42 of 42 pass (VALIDATION.md:54).

### Other facts about where things stand

- **Releases.** The latest is v0.5.0, from 1 December 2026
  (`gh release list`). All of Phase A sits under `[Unreleased]`
  (CHANGELOG.md:5-120).
- **CI.** The `Test Suite` run on `master` for the PR #72 merge was still
  in progress when I checked (run 50544395356; `gh run list`). Its
  predecessors passed.
- **Issues.** None, open or closed (`gh issue list --state all` returns
  nothing).
- **Pull requests.** Ten Dependabot PRs have been open since 7 December
  2026: #61 to #70 (https://github.com/br24563/Kestrova/pulls). They
  include:
  - new NumPy and SciPy floors, `numpy>=2.5.5` (#64) and `scipy>=1.18.1`
    (#66), which bear on reproducible results (see Gap G6);
  - frontend major versions: tailwindcss 4 (#69), @vitejs/plugin-react 6
    (#67), jsdom 31 (#63) and @typescript-eslint 8 (#70).

  A previous batch was combined into one PR, #59
  (https://github.com/br24563/Kestrova/pull/59).

- **Left over from Phase 1, scheduled nowhere.** `surfaces.py`,
  `mechanical.py` and `glass_optimization.py` are still exported from
  `backend/optics/__init__.py:19, 32, 34`. ROADMAP.md:57-60 records them as
  left, but no phase removes them.

---

## 2. What comes next, per the plan

The plan's order is strict: trust before features, Phase B starts when
Phase A's gate passes, and 1.0 is Phase A plus Phase B (ROADMAP.md:21-22).

### First, finish Phase A (what the plan itself leaves open)

- **A8, left:** "OPD and diffraction MTF against Optiland, and other
  wavelengths" (ROADMAP.md:132-134).
- **A8, the aiming fix:** "start those rays near the first surface"
  (ROADMAP.md:136-140).
- **A8/A6:** the Zemax odd-asphere disagreement (ROADMAP.md:140-141).
- **Moving B1 forward.** "Setup items that the Phase A designs need may
  move into Phase A" (ROADMAP.md:179-180). That fits the off-axis TMA,
  which needs decenter-and-return (CANDIDATES.md:13-15).

### Phase B, everyday design (ROADMAP.md:177-201), "in this order"

| #   | Item                                                                                                                   | Stated reason                                                                                                                                                                                                          | State of the code                                                                                                                                                                                                                                                                                                              |
| --- | ---------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| B1  | Aperture by F-number, image NA and object NA; fields of 90 degrees or more; decenter-and-return and bend (:182-187)    | Angle fields are direction tangents, which end at 90 degrees, so the 92.5-degree fisheye is analysed only to 89 (:183-186). Common specs for camera, microscope and fisheye lenses (PROFESSIONAL_TIER_RESEARCH.md:463) | Not started. The aperture is only `entrance_pupil_diameter` or the stop size (`backend/optics/lens_data.py:557-560`). There are three field types (`lens_data.py:568`; `fields.py:4-11`). The only decenter is a coordinate-break surface type (`lens_data.py:76-88`; nothing in the code matches decenter-and-return or bend) |
| B2  | Real-ray data at any surface; user-defined targets in Python; MTF at chosen frequencies; Zernike terms (:188-191)      | "Real merit functions need them" (PROFESSIONAL_TIER_RESEARCH.md:463). Decision 11: targets are added when designs need them (ROADMAP.md:27)                                                                            | Not started. There are 19 constraint kinds and none is MTF, Zernike, a ray at any surface or user-defined (`lens_data.py:341-361`)                                                                                                                                                                                             |
| B3  | Tolerancing: cross terms, MTF as a metric, all zoom positions in one run (:192-194)                                    | "Yield prediction is what a shop prices on" (PROFESSIONAL_TIER_RESEARCH.md:465)                                                                                                                                        | Not started. The docstring says "cross terms between tolerances neglected" (`backend/optics/tolerancing.py:31`), and RMS wavefront is the only metric (PROFESSIONAL_TIER_RESEARCH.md:76)                                                                                                                                       |
| B4  | Profile, parallelize finite differences first, analytic derivatives only if the profile shows they dominate (:195-198) | Decision 12 (ROADMAP.md:28). DLS cost scales with variables times traces (PROFESSIONAL_TIER_RESEARCH.md:464)                                                                                                           | Not started. `backend/optics/lens_optimize.py` has no process or thread pool (a search for Pool, concurrent and multiprocessing finds nothing). The baseline is 43 s for the 19-surface lens (ROADMAP.md:74-76)                                                                                                                |

Phase B is done "when each item is validated against the Phase A
references or a closed form" (ROADMAP.md:200-201).

### After 1.0, and in parallel

- **Phase C** (ROADMAP.md:203-232), "ordered by what users ask for".
  There are no issues yet, so there is no signal of what users want.
- **Product, in parallel** (ROADMAP.md:234-245): signing, a Linux CI
  build, an Intel Mac warning, pinned dependency locks, code quality, and
  later auto-update and accessibility. None of these is done (Gaps G5 to
  G7).

---

## 3. Plan against reality

| #   | Claim                                                                                                                                                                                                        | Reality                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              | Kind                                     |
| --- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ---------------------------------------- |
| R1  | The odd-asphere failures happen because "Kestrova writes PARM n as the coefficient of r^n ... and Optiland reads it otherwise" (`test_reference_programs.py:150-155`; VALIDATION.md:130; ROADMAP.md:140-141) | <ul><li>Optiland 0.6.3 reads `PARM n` into `param_{n-1}` ([parser.py@v0.6.3](https://github.com/optiland/optiland/blob/v0.6.3/optiland/fileio/zemax/reader/parser.py), `_read_surface_parameter`).</li><li>It takes `param_0..7` as the odd-asphere coefficients ([converter.py@v0.6.3](https://github.com/optiland/optiland/blob/v0.6.3/optiland/fileio/zemax/reader/converter.py), `_configure_surface_coefficients`).</li><li>Its sag adds `Ci * r ** (i + 1)` ([odd_asphere.py@v0.6.3](https://github.com/optiland/optiland/blob/v0.6.3/optiland/geometries/odd_asphere.py), `sag`).</li><li>So Optiland also reads `PARM n` as the r^n coefficient, which is Kestrova's convention.</li><li>OpticStudio's help says Odd Asphere parameters 1 to 8 hold β1 to β8 ([Odd Asphere](https://ansyshelp.ansys.com/public/Views/Secured/Zemax/v251/en/OpticStudio_User_Guide/OpticStudio_Help/topics/Odd_Asphere.html)). The type holds 8 terms at most; higher orders need Extended Odd Asphere, which has up to 240 terms and a normalization radius ([Extended Odd Asphere](https://ansyshelp.ansys.com/public/Views/Secured/Zemax/v251/en/OpticStudio_User_Guide/OpticStudio_Help/topics/Extended_Odd_Asphere.html)).</li><li>Kestrova's writer drops terms beyond r^8 with a warning (`lensfile.py:1626-1629`). us7280289-ex1 has nonzero r^9 and r^10 terms on two surfaces (the `odd` and `even` arrays in `tests/corpus/lenses/us7280289-ex1.json`). The committed `inputs/us7280289-ex1.zmx` stops at `PARM 8` on every surface.</li><li>`test_corpus_lensfiles.py:50-53` already records that both lenses lose these terms and that their results change (`True`).</li><li>`tools/reference_inputs.py` ignores the writer's warnings (no `warn` in the file), although its own docstring says "The three programs must model exactly the same lens" (:15).</li></ul>The likely cause _(inference, strong; I did not rerun Optiland)_: Optiland traced a lens without its r^9 and r^10 terms. That would explain the 1.1e-2 mm and 1.5 mm differences (VALIDATION.md:80, 114). | Misdiagnosis in test, report and roadmap |
| R2  | A9 covers "decenters" (ROADMAP.md:145-146)                                                                                                                                                                   | No corpus lens has a decenter or tilt. The only candidate, US 4,265,510, waits for B1 (CANDIDATES.md:13-15)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          | A9 marked done; coverage incomplete      |
| R3  | A9 covers "wide field" (ROADMAP.md:146)                                                                                                                                                                      | Both programs trace only 6 of 18 rays on the fisheye US 7,046,458, the eyepiece US 4,286,844 and the wide-angle US 7,684,127 (VALIDATION.md:89-90, 109-110, 115-116). So their off-axis real rays are not checked by either program. My reading is that 6 rays is one field of three _(inference)_. The aiming in `tools/reference_programs.py:96-104` raises "ray aiming did not converge" (:93) _(inference: that is why those rays are missing)_                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | Coverage hole not reported as one        |
| R4  | The ray-aiming failures are misses "by up to about 1e-5 mm" (VALIDATION.md:128)                                                                                                                              | The fault is also functional: Kestrova fails to trace rays that both programs trace, 16 rays across 9 lens positions ("not traced by Kestrova" in VALIDATION.md:85-122). The test treats that as a failure (`test_reference_programs.py:218`). A user would see missing rays, not just a small error _(inference)_                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   | Severity understated                     |
| R5  | Decision 10: Intel Macs are unsupported, with a warning (ROADMAP.md:26, 239-240)                                                                                                                             | CI still builds an Intel dmg (`.github/workflows/desktop.yml:44-45`). README.md:28 advertises "Apple Silicon and Intel" and desktop-app/README.md:27 lists the x64 dmg. No warning exists: `desktop-app/electron/*.js` has no match for intel, x86_64, arch or numba                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 | Decision not carried out                 |
| R6  | ARCHITECTURE.md:11-13: "The engine is never checked against itself"                                                                                                                                          | TESTING.md:16-24 names three consistency checks. A1 fixed the README but not ARCHITECTURE                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            | Stale doc                                |
| R7  | README.md:18-20: "values printed in eight patents, and ray-optics on one reference triplet"; README.md:196-205 lists the validation without Optiland or the prescription closed forms                        | 18 patents, and both programs on 27 lens positions (VALIDATION.md)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   | Stale (understates)                      |
| R8  | README.md:224 describes ROADMAP.md as a "Comparison with Code V and the plan to close the gaps"                                                                                                              | ROADMAP no longer compares with Code V and bars CODE V use (ROADMAP.md:255-265)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      | Stale                                    |
| R9  | ROADMAP's status table (:36-48): project files have "no format version"; validation is "ray-optics on one triplet ... eight patents"                                                                         | A3, A8 and A9 changed both rows. The table is labelled "As of version 0.5.0" (:33), so it is technically accurate but misleading                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     | Stale                                    |
| R10 | CI comment: "The gate is a ratchet at the current coverage (80.6%)" (`.github/workflows/test.yml:39-40`)                                                                                                     | TESTING.md:36-37 says 87 %, and the gate is still 80 (test.yml:45). The ratchet was not raised                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       | Stale (A1 left half done)                |
| R11 | The `lensfile.py` module docstring lists surfaces "(standard, even asphere, Zemax paraxial, coordinate breaks)" (:6-7)                                                                                       | The same docstring later lists ODDASPHE and TOROIDAL (:55-56), and README.md:116-117 lists six `.zmx` types                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          | Minor                                    |
| R12 | Roadmap code quality: "move CPU-bound work in async endpoints off the event loop" (ROADMAP.md:242-243)                                                                                                       | `backend/api/main.py` has 60 `async def` handlers, for example `/api/trace` (:425), `/api/analyze` (:450) and `/api/lens/global-optimize` (:716), and none uses `run_in_threadpool`, `to_thread` or `run_in_executor`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                | Not started (as planned)                 |

---

## 4. Gaps and risks for 1.0 and professional tier

- **G1. The gate's "known difference" clause is open to interpretation.**
  ROADMAP.md:169-171 accepts "known, explained" misses. Read loosely,
  Phase A is passable today with 24 strict expected failures. Read
  strictly, the aiming fix (which moves every snapshot, PR #72) and the
  odd-asphere input fix (R1) come first.
- **G2. OPD, MTF and tolerance thresholds have no program reference.**
  The thresholds table (ROADMAP.md:158-165) sets OPD at 1e-4 waves, MTF at
  0.005 and sensitivities at 5 %, but only first order and rays are
  compared. Optiland v0.6.3 ships `wavefront/opd.py`, `mtf/fft.py`,
  `psf/huygens_fresnel.py` and `tolerancing/sensitivity_analysis.py`
  ([tree@v0.6.3](https://github.com/optiland/optiland/tree/v0.6.3/optiland)),
  so it could serve as a reference for all three. Whether its
  definitions match Kestrova's (reference sphere, pupil sampling, MTF
  normalisation) is not checked _(inference)_.
- **G3. The aiming algorithm is shared with the references.** Both
  references are aimed by `aim_and_trace` in `tools/reference_programs.py`,
  "the way Kestrova aims them", with each program's own tracer (:22-24,
  96-104). The comparison therefore checks Kestrova's tracer and stop
  definition, not its aiming method on its own terms. The two programs
  agree to 1e-13 mm, so the target is well defined _(inference)_.
- **G4. The reference versions are pinned, and Optiland has moved on.**
  The pins are `rayoptics==0.9.12 optiland==0.6.3`
  (`tools/reference_programs.py:9`). Optiland 0.6.3 was released on
  2026-10-11. After it, Optiland merged "include the r^2 term of even/odd
  aspheres in paraxial power" (#1131, 2026-11-10) and "use flat
  expressions for an infinite radius" (#1341, 2026-12-15)
  ([commits](https://github.com/optiland/optiland/commits/master/optiland/geometries/odd_asphere.py)).
  ray-optics cannot read Code V's odd polynomial or the two mirror systems
  (VALIDATION.md:134-137). There is no policy for when to bump the pins.
- **G5. Signing is decided but not set up.** Decision 2 wants installers
  that do not warn (ROADMAP.md:18), but signing runs only "unless these
  repository secrets exist" (`desktop.yml:8-18`). `gh secret list` shows
  no repository secrets _(inference: none are configured, or the token
  cannot list them)_. Certificates cost money, and the project is free
  and has no paid tier (Decision 2).
- **G6. Builds are not reproducible.**
  - `backend/requirements.txt` has only `>=` floors, and pytest is among
    the runtime requirements.
  - The desktop build installs from it (`desktop.yml:69`).
  - There are no lock files (no `*.lock` in `backend/`).
  - Dependabot #64 and #66 would raise the NumPy and SciPy floors without
    pinning them.
- **G7. There is no Linux build.** The desktop matrix is Windows, macOS
  arm64 and macOS x64 (`desktop.yml:38-45`). ROADMAP.md:239 plans a Linux
  CI build.
- **G8. Opening an existing design.** The research called this "the most
  common way a professional will first try Kestrova" _(its inference,
  PROFESSIONAL_TIER_RESEARCH.md:55-56)_. Two things stand in the way:
  - private (PRV) glasses in `.seq` files are rejected (CHANGELOG.md:79),
    and private catalogues are Phase C (ROADMAP.md:223-224);
  - `.zmx` multi-configuration is Phase C (ROADMAP.md:225-226), so a zoom
    lens from OpticStudio opens at one position only.
- **G9. The research's Phase B was cut down, and the cut parts went to
  Phase C.**
  - B5, the analyses (footprint, distortion grid, line spread), and B6,
    private catalogues (PROFESSIONAL_TIER_RESEARCH.md:466-467), are now
    Phase C (ROADMAP.md:218-224).
  - The research's tolerancing item also had tilt and decenter
    compensators and more tolerance types (PROFESSIONAL_TIER_RESEARCH.md:465).
    ROADMAP's B3 keeps cross terms, MTF and zoom only (ROADMAP.md:192-194).
    Compensators are still back focus and thicknesses only
    (PROFESSIONAL_TIER_RESEARCH.md:179-180).

  This is a deliberate narrowing, but nothing says why.

- **G10. Two system models, and no phase retires one.** The analyses
  still run on `OpticalSystem` through `to_system()` (ARCHITECTURE.md:72-94).
  Only `wavefront.py`'s port is planned (ROADMAP.md:220). The Phase 1
  leftovers (§1) change the public API when removed. Breaking it before
  1.0 is cheaper than after _(inference)_.
- **G11. B2's user-defined Python targets meet the console's isolation
  model.** The console runs every script in a freshly spawned process
  with a time limit (ARCHITECTURE.md:115-120). A merit target evaluated
  once per finite-difference step would be very slow that way, and unsafe
  in-process _(inference)_. The roadmap does not say which.
- **G12. B4 has no target.** "Profile ... parallelize first"
  (ROADMAP.md:195-198) gives no wall-clock goal or benchmark for "done".
  Cross terms in B3 add a pairwise term per pair of tolerances
  _(inference)_, so B3 may need B4 first, which reverses the stated order.
- **G13. Phase A is unreleased.** All of it is under `[Unreleased]`
  (CHANGELOG.md:5). Decision 6 keeps releases at 0.x until 1.0, but says
  nothing about cutting a 0.6.0 for Phase A.
- **G14. No user signal.** There are no GitHub issues, and Phase C is
  "ordered by what users ask for" (ROADMAP.md:205). There is no channel
  for asking users _(inference)_.

---

## 5. Open questions for the owner

1. **The gate.** Do the 24 strict expected failures count as "known,
   explained differences" that let Phase A pass (ROADMAP.md:169-171)? Or
   must the aiming fix, which moves every snapshot, land before Phase B
   starts?
2. **OPD and MTF.** Must OPD (1e-4 waves) and diffraction MTF (0.005)
   against Optiland be in Phase A's gate, or can Phase A close with those
   rows marked "no program reference"? If they stay, which Optiland
   definitions (reference sphere, pupil sampling, MTF normalisation)
   should Kestrova be matched against?
3. **Colour.** Is d-line-only agreement acceptable for Phase A? If not,
   should each program be given Kestrova's tabulated index at every
   wavelength, as `index.json` already does for the d line
   (`tools/reference_inputs.py:16-18`)?
4. **Decenters in the set.** Should decenter-and-return move from B1
   into Phase A, as ROADMAP.md:179-180 allows, so that the TMA
   (US 4,265,510) joins the set and A9's "decenters" holds? Or should
   "decenters" come off A9's coverage list?
5. **The odd-asphere input.** Once R1 is confirmed, which fix? Options:
   - write OpticStudio's Extended Odd Asphere, whose `.zmx` syntax is as
     unchecked as the other A6 leftovers;
   - build those lenses in Optiland through its Python API in
     `reference_programs.py`;
   - exclude lenses with terms beyond r^8 from the Optiland comparison.
6. **Tolerancing references.** For the 5 % sensitivity and Monte Carlo
   yield thresholds, is Optiland's `sensitivity_analysis` an acceptable
   reference, or are closed forms the only reference for B3?
7. **Pins.** When may the reference program versions be raised?
   Optiland has fixed odd-asphere paraxial power and flat-radius handling
   since 0.6.3. Does raising a pin need anything beyond regenerating the
   results?
8. **Corpus size.** Is 23 designs enough against the "about 25" target,
   or should two more be added? The candidates are #10 (Schmidt-Cassegrain)
   and #14 (Kodak printer lens) from CANDIDATES.md:43, 47.
9. **Release.** Should 0.6.0 be cut now, as a "trust" release with
   VALIDATION.md, or only once the gate passes?
10. **Intel Mac.** Decision 10 says unsupported with a warning. Should CI
    stop building the x64 dmg (`desktop.yml:44-45`) and README stop
    advertising it, or keep building it with the warning added?
11. **Signing.** Who supplies, and pays for, the Windows certificate and
    the Apple Developer ID? Is a signed installer a 1.0 requirement or
    only "in parallel"?
12. **1.0 and product work.** Are the Linux build, lock files and
    event-loop fix release criteria for 1.0, or truly optional?
13. **B2's Python targets.** In the optimizer's own process (fast, but no
    isolation), or sandboxed per call (safe, but slow)? Who is trusted to
    write them?
14. **B4.** What benchmark and time define "done"? For example, the
    19-surface lens at 43 s (ROADMAP.md:74-76) brought down to what? And
    may B4 go before B3?
15. **The scope Phase B dropped.** Is it acceptable for 1.0 that a `.seq`
    file with private glasses is rejected and an OpticStudio zoom opens at
    one position (G8)? Or should private catalogues and `.zmx`
    multi-configuration move into Phase B?
16. **Legacy API.** Should `surfaces.py`, `mechanical.py`,
    `glass_optimization.py` and the `OpticalSystem` analysis path be
    retired before 1.0, while breaking the public engine API is still
    cheap?
17. **Dependabot.** Combine #61 to #70 into one PR, as #59 did, or take
    the frontend majors (Tailwind 4, plugin-react 6) separately?

---

## 6. Candidate next steps, ranked

1. **Fix infinite-object ray aiming (S to M).** Start the rays of an
   infinite object near the first surface, then regenerate the snapshots
   and review the diff.
   - Clears up to 21 strict expected failures and the 16 rays Kestrova
     does not trace (R4; `test_reference_programs.py:143-180`).
   - The root cause is located: `raytrace.py:1923-1926` with
     `lens_data.py:71`.
   - This is the plan's own next step (ROADMAP.md:136-140).
2. **Correct the odd-asphere comparison (S).** Make
   `tools/reference_inputs.py` refuse writer warnings, or route around
   them (Q5). Then fix the KNOWN reason in the test, in VALIDATION.md and
   in ROADMAP.md:140-141.
   - Two of the remaining three failures go or get an honest reason (R1).
   - This also settles A6's open question on `PARM` meaning: Optiland and
     OpticStudio's help agree with Kestrova.
3. **Investigate the wide-field coverage hole (S).** Find out why both
   programs trace only 6 of 18 rays on the fisheye, eyepiece and
   wide-angle (R3), and list it in VALIDATION.md's "not validated yet".
   Without this, "wide field" in A9 is unverified off-axis.
4. **OPD and diffraction MTF against Optiland (M).** This is the
   remaining A8 work (ROADMAP.md:132-134), and the gate names it
   (:174-175). Optiland 0.6.3 has the modules (G2). Decide Q2 first.
5. **A doc-drift pass (S).** Fix R5 to R11: README's Intel and
   validation lines, ARCHITECTURE principle 3, ROADMAP's status table,
   the CI coverage comment and ratchet, the lensfile docstring. A1's own
   rule is "state what is true today" (ROADMAP.md:90).
6. **Close Phase A and release 0.6.0 (S).** Once Q1 to Q4 are decided,
   record the gate's result in ROADMAP.md and publish VALIDATION.md with
   the release (TESTING.md:142-146).
7. **B1, lens setup (M).** Aperture by F-number and NA, fields of 90
   degrees or more, and decenter-and-return. This is first in Phase B
   (ROADMAP.md:182-187). Decenter-and-return also unblocks the TMA for
   the set (Q4).
8. **In parallel: dependency hygiene (S).** Triage Dependabot #61 to #70
   and add release lock files (ROADMAP.md:241-242; G6). Results that move
   with a NumPy upgrade undercut the validation report _(inference)_.

---

## 7. Checks made after this note

Both were run from scripts outside the repository, against the
`.venv-references` environment (rayoptics 0.9.12, optiland 0.6.3).

**R1 confirmed.** The two odd-asphere lenses were traced with Optiland
0.6.3 through the comparison's own aiming (`optiland_results` in
`tools/reference_programs.py`). Reading the committed `.zmx` reproduced
the committed Optiland rays exactly. Building every odd surface through
Optiland's `OddAsphere` constructor with all ten terms gave:

| Lens                     | Optiland against Kestrova, committed | With every term              |
| ------------------------ | ------------------------------------ | ---------------------------- |
| `phone-camera-us7535658` | 1.5 mm; 2 rays not traced            | 8.2e-11 mm; every ray traced |
| `us7280289-ex1`          | 1.1e-2 mm                            | 8.5e-7 mm                    |

Kestrova tracing the lens cut to r^8 agrees with the committed Optiland
rays to within 1e-6 mm (7.4e-7 and 8.5e-7 mm), so truncation is the only
difference. Optiland's Zemax converter keeps 8 odd terms
(`fileio/zemax/reader/converter.py:276`), but the `OddAsphere` class
takes any number. The 8.5e-7 mm on `us7280289-ex1` (field 1, px 0.7)
appears with and without the extra terms and does not change when
Optiland's intersection tolerance is tightened from 1e-10 to 1e-14; its
cause is not yet known. The citation `lensfile.py:1626-1629` is the
warning; the loop that writes only `PARM 3` to `8` follows at :1630.

**OPD and MTF definitions.** Kestrova's (in `backend/optics/`) against
Optiland 0.6.3's (in its `wavefront/`, `mtf/` and `psf/` modules):

- **They agree** on the OPD sign (W = OPL(chief) − OPL(ray)), the
  reference-sphere centre (the real chief ray's image point), the
  in-phase launch of an infinite object, and MTF normalisation (to 1 at
  zero frequency).
- **Settings bring Optiland to Kestrova's definitions:**
  `set_aiming("iterative")` (Kestrova aims at the real stop; Optiland's
  default is the paraxial entrance pupil); `strategy="chief_ray"`,
  `remove_tilt=False`, `distribution="uniform"`, `num_rays=n` for OPD;
  `FFTMTF(num_rays=n, grid_size=2n)` for MTF (Optiland's default grid
  quietly halves the sampling). Fields are passed as explicit angles:
  Kestrova's field fraction is linear in tan θ, Optiland's in θ. Units
  differ (metres against waves; cycles/m against cycles/mm).
- **No setting closes these:**
  - Sphere radius: Kestrova's runs along the chief ray to the paraxial
    exit-pupil plane (`raytrace.py:2290-2294`); Optiland's is a straight
    line to the on-axis exit-pupil point. Second order off axis.
  - Exit pupil and image index: Kestrova's are per wavelength
    (`pupil.py:117-118`); Optiland's are at the primary wavelength only.
  - MTF frequency scale: Kestrova uses one scale from the on-axis real
    marginal NA for every field and direction (`pupil.py:61-76`);
    Optiland's is per field and per direction. Here Kestrova is
    nonstandard, and a 1 % scale error near half the cutoff costs about
    0.006 MTF.
  - Tangential and sagittal: Kestrova rotates them with the field
    azimuth; Optiland always uses the pupil axes.
  - Polychromatic MTF: Optiland's `FFTMTF` handles one wavelength and
    returns only the modulus; Kestrova sums complex OTFs. The OTF phases
    have opposite signs.
- **Kestrova's two RMS wavefront figures differ.** The analysis path
  (`pupil.wavefront_grid`) removes piston only, on a square grid
  (`pupil.py:49-53`); the merit path removes piston and tilt by
  least squares on Gaussian rings (`merit.py:116-131`).

---

## Sources

**Repository:**

- ROADMAP.md, PROFESSIONAL_TIER_RESEARCH.md, VALIDATION.md, CHANGELOG.md,
  TESTING.md, ARCHITECTURE.md, PROJECT_FORMAT.md, README.md,
  desktop-app/README.md, backend/tests/corpus/CANDIDATES.md
- backend/optics/lens_data.py, raytrace.py, fields.py, tolerancing.py,
  lens_optimize.py, io/lensfile.py, \_\_init\_\_.py; backend/api/main.py;
  backend/requirements.txt
- backend/tools/reference_inputs.py, reference_programs.py
- backend/tests/test_reference_programs.py, test_corpus_lensfiles.py,
  test_reference_lenses.py, tests/corpus/lenses/\*.json,
  tests/references/programs/inputs/\*.zmx
- .github/workflows/test.yml, lint.yml, desktop.yml

**Git:** commits `e2958bc`, `74fb055`, `f9ff7f3`, `eedc118`, `f5e14df`,
`5b2ff24`, `1c9faee`, `425504c`, `3fe0c11`, `1be6ac4`, `c44cbab`,
`71de322`, `33f9366`, and merge `6ef7d28`; tags `v0.3.0` to `v0.5.0` and
`archive/non-sequential`.

**GitHub (read only):**

- PR #72, https://github.com/br24563/Kestrova/pull/72 (merged 2026-12-19)
- PR #71, https://github.com/br24563/Kestrova/pull/71 (merged 2026-12-16)
- PR #59, https://github.com/br24563/Kestrova/pull/59
- Dependabot PRs #61 to #70, https://github.com/br24563/Kestrova/pulls
- Issues: none
- Releases: https://github.com/br24563/Kestrova/releases

**External:**

- Optiland v0.6.3 source:
  https://github.com/optiland/optiland/blob/v0.6.3/optiland/fileio/zemax/reader/parser.py,
  .../reader/converter.py and .../geometries/odd_asphere.py; module tree
  https://github.com/optiland/optiland/tree/v0.6.3/optiland; release
  dates from the GitHub releases API; later fixes from
  https://github.com/optiland/optiland/commits/master/optiland/geometries/odd_asphere.py
- ray-optics tags (latest v0.9.12): https://github.com/mjhoptics/ray-optics/tags
- OpticStudio 2025 R1 help, Odd Asphere:
  https://ansyshelp.ansys.com/public/Views/Secured/Zemax/v251/en/OpticStudio_User_Guide/OpticStudio_Help/topics/Odd_Asphere.html
  (the sag formula is an image; the parameter mapping is in the text)
- OpticStudio 2025 R1 help, Extended Odd Asphere:
  https://ansyshelp.ansys.com/public/Views/Secured/Zemax/v251/en/OpticStudio_User_Guide/OpticStudio_Help/topics/Extended_Odd_Asphere.html
