# Kestrova: what comes next, and what professional tier requires

Research note, December 2026, written against branch `codev-files` at
commit `aebaca3` plus uncommitted work in `backend/optics/io/lensfile.py`.
It compares Kestrova with CODE V and OpticStudio and recommends next steps.

**Status (December 2026).** The maintainer has since decided the open
questions; [ROADMAP.md](ROADMAP.md) records the decisions and the plan,
and is current where the two differ. Above all, CODE V is **not** used to
validate Kestrova: Keysight's EULA bars it (see
[CODE V licence](#code-v-licence)), so recommendations 1 and 2 and Phase
A below were revised to use independent references. Citations of the
form `ROADMAP.md:N` refer to ROADMAP.md at commit `aebaca3`, before its
rewrite.

**Method.** Kestrova's state comes from its source and tests. Where the
docs disagree with the code, both are cited. CODE V facts come from the
CODE V 2025.03 help, read through the local codev-mcp manual index and
cited by page id and title as `[CV page-id]`, and from Keysight's product
page. OpticStudio facts come from the Ansys OpticStudio 2025 R1/R2 help
and Synopsys' product page. Open-source peers are cited from their own
READMEs and docs. Claims marked _(inference)_ were reasoned out, not read.
Some CODE V pages are cited from their title and search snippet only; the
Sources section says which.

**Market note.** synopsys.com's CODE V page now redirects (HTTP 301) to
Keysight, whose page carries a Keysight copyright and names CODE V 2026
as the latest release [KS-CV]. ansys.com's OpticStudio page redirects to
ansys.synopsys.com, copyright "Synopsys, Inc. and ANSYS, Inc." [SN-OS].
So both reference products have changed owners recently, but both
continue under their names.

---

## Summary: the highest-leverage next steps, ranked

1. **Validate against independent references (L, start now).** The
   regression snapshots are labelled "NOT validation"
   (backend/tests/test_corpus_regression.py:4), and no test compares
   MTF, PSF or tolerancing with another program. _Revised:_ the first
   draft proposed a CODE V cross-check harness, which CODE V's licence
   bars (see [CODE V licence](#code-v-licence)). The adopted plan checks
   Kestrova against closed forms, against ray-optics (BSD-3-Clause) and
   Optiland (MIT) run on Kestrova's own lens files, and against about 25
   published designs from expired patents (ROADMAP.md, Phase A).
   Professional users would weigh this above any one feature
   _(inference)_.
2. **Read more of the `.seq` format (M, under way).** The old roadmap
   listed glass codes, older catalogue names, private glasses and
   aperture qualifiers as unread (ROADMAP.md:104-107). Uncommitted work
   reads CODE V's SPECIAL materials, lead-free successor glasses and
   glass codes (`611.572`), and rejects private catalogues with a message
   (`_CODEV_SPECIAL`, `_catalog_glass` in the working-tree diff of
   backend/optics/io/lensfile.py). The aperture qualifiers `CIR EDG` and
   `OBS` remain. Opening an existing design is the most common way a
   professional will first try Kestrova _(inference)_. Tests use
   hand-written and Kestrova-written files, not CODE V's samples.
3. **Complete the basic prescription (M).**
   - Pupil specification by F-number, image NA and object NA, besides
     EPD. CODE V offers EPD, FNO, NA and NAO [CV 3767]; Kestrova has only
     an entrance pupil diameter or the stop size
     (backend/optics/lens_data.py:557-560).
   - Fields at and beyond 90 degrees (ROADMAP.md:83-87).
   - Decenter types: CODE V has basic, decenter-and-return, return to
     surface, reverse and decenter-and-bend [CV 3817]; Kestrova has
     coordinate breaks only (backend/optics/lens_data.py:253-259).
4. **Widen merit operands and speed up derivatives (M-L).** Kestrova has
   19 property kinds (backend/optics/lens_data.py:341-361). OpticStudio
   lists roughly 400 operands [OS-OPS], including real-ray data at any
   surface (REAX, REAY, RANG), diffraction and Huygens MTF (MTFT, MTHT)
   and user-programmed operands (ZPLM, UDOC). CODE V has an MTF error
   function [CV 4559]. Kestrova's derivatives come from finite differences
   (backend/optics/lens_optimize.py:7), which costs one full trace per
   variable per iteration.
5. **Widen tolerancing to the metrics shops use (M-L).** Kestrova's only
   metric is RMS wavefront (backend/optics/tolerancing.py:23), it drops
   cross terms between tolerances (backend/optics/tolerancing.py:31) and
   it handles one configuration (no configuration handling in
   backend/optics/tolerancing.py). CODE V's TOR covers RMS wavefront,
   diffraction MTF, fiber coupling, polarization-dependent loss and
   Zernike terms, "tolerance cross-terms included" [CV 3110].
   OpticStudio adds RMS spot, merit function, boresight and user-script
   criteria [OS-TOL].
6. **Stabilise the product (S-M each).**
   - A versioned native project file.
   - One Code V writer instead of two.
   - The compiled trace on every platform.
   - Linux builds.
   - Auto-update.

   See "Engineering maturity" below.

7. **Then physical optics:** Huygens PSF on tilted or curved image
   surfaces [OS-HUY], then beam propagation (CODE V's BSP [CV 135],
   OpticStudio's POP [OS-POP]). ROADMAP Phase 5 already plans this
   (ROADMAP.md:133-141).
8. **Decide non-sequential scope** (see Open questions). The current
   `nsc/` package is a prototype that is not connected to the lens
   (details below).

---

## Current state: what Kestrova does today

### Lens model

- **One prescription model, `LensData`.** It holds surfaces, the object,
  the aperture, wavelengths with weights, the field table, constraints,
  configurations, the zoom table and the merit function
  (backend/optics/lens_data.py:542-600). The analyses still run on the
  older `OpticalSystem` model through `to_system` / `_merit_system`
  (backend/optics/lens_data.py:1629-1656), as ROADMAP.md:42-44 says.
- **11 surface types** (backend/optics/lens_data.py:76-88):
  - standard, even asphere (A4..A20) and odd asphere (A3..A19);
  - Forbes Q (Qbfs/Qcon, q0..q12);
  - toroid;
  - Zernike (Noll Z1..Z37) and XY polynomial (order 10);
  - diffractive (rotationally symmetric phase r^2..r^20);
  - paraxial;
  - coordinate break;
  - `component`, a fallback.

  Parameter lists are at backend/optics/lens_data.py:94-153.
  Obscurations and circular, rectangular or elliptical apertures are at
  backend/optics/lens_data.py:226-235.

- **Solves and pickups.** Solves: marginal and chief ray height and
  angle, and F-number (backend/optics/lens_data.py:89-94). Pickups are at
  backend/optics/lens_data.py:172.
- **Fields.** Three field types: object height, angle and paraxial image
  height (backend/optics/fields.py:4-11). Weights and vignetting factors
  are carried, and vignetting maps to Code V's factors
  (backend/tests/test_fields.py:11).
- **Configurations.** A zoom table of per-configuration values
  (backend/optics/lens_data.py:446, 579-597, 721-800).

### Ray tracing

- **Exact 3D sequential trace** (backend/optics/raytrace.py:1637).
- **Robust intersection.** Newton's method is used, with a bracketing
  fallback for strongly aspheric surfaces
  (backend/optics/raytrace.py:1372-1491, CHANGELOG.md:27-33).
- **Ray aiming.** Damped Newton, with continuation for wide angles
  (backend/optics/raytrace.py:1872-2186, CHANGELOG.md:57-71).
- **Grating equation** at diffractive surfaces
  (backend/optics/raytrace.py:1707).
- **Optional Numba kernel** (backend/optics/\_fasttrace.py:37-45). It is
  not installed on Intel Macs (backend/requirements.txt:7).
- **Benchmark.** A 19-surface aspheric lens optimizes in 43 s with the
  kernel, against 7.6 h with NumPy (ROADMAP.md:74-79,
  CHANGELOG.md:42-44). So an Intel Mac user sees the slow path
  _(inference from requirements.txt:7)_.

### Optimization

- **Damped least squares with exact constraints** (Lagrange multipliers,
  an active set for inequalities). Derivatives come from finite
  differences (backend/optics/lens_optimize.py:1-20, 331).
- **Merit.** Transverse ray error or wavefront, plus weighted operands
  and a desensitizing term (backend/optics/lens_data.py:461-540).
- **Global search.** Sobol multi-start across processes
  (backend/optics/global_lens.py:1-12, 116, 158-165). Its test checks
  that it finds two independently computed achromat solutions
  (backend/tests/test_global_lens.py:1-11).
- **Glass work.** Model glasses snapped to catalogue glasses
  (backend/optics/lens_optimize.py:798-874) and a glass-substitution
  expert (backend/optics/glass_expert.py:47).

### Tolerancing

- **13 tolerance types:** DLF, DLR, DLT, DLN, DLV, DSX/Y, TRX/Y, DLX/Y
  and BTX/Y (backend/optics/tolerancing.py:53-67).
- **Wavefront-differential model.** It is quadratic per tolerance, with
  cross terms neglected and linear compensators
  (backend/optics/tolerancing.py:28-36).
- **Inverse limits** (backend/optics/tolerancing.py:579) and an exact
  Monte Carlo that re-traces and re-compensates every trial
  (backend/optics/tolerancing.py:624).
- **Compensators:** back focus or thicknesses only
  (backend/optics/tolerancing.py:127).

### Analyses

- **MTF.** FFT and Hopkins direct integration, polychromatic, through
  focus and across field (backend/optics/mtf_analysis.py:1-17, 396-629).
- **PSF.** FFT PSF with encircled and ensquared energy
  (backend/optics/image_quality.py:1-14, 62).
- **Field plots.** Distortion, F-theta distortion, lateral colour and
  relative illumination (backend/optics/image_quality.py:15-25, 183;
  backend/optics/illumination.py:1-18).
- **Aberrations and wavefront.** Seidel sums
  (backend/optics/raytrace.py:2338), OPD
  (backend/optics/raytrace.py:2244), and Zernike fit and interferogram
  (backend/optics/wavefront.py:1-11).
- **Image simulation** with a sensor model
  (backend/optics/imaging.py:1-15, 761).
- **Polarization ray trace.** A 3x3 PRT matrix, with Fresnel and
  thin-film coefficients (backend/optics/polarization_trace.py:1-20).
- **Ghosts.** Exact double-bounce ghosts
  (backend/optics/ghost_trace.py:1-17).
- **Environment.** Temperature and pressure with Edlen air and Schott
  dn/dT (backend/optics/environment.py:1-20).
- **Paraxial Gaussian beams** (backend/optics/physical/gaussian.py:1-2).

### Interchange and output

- **Lens files.** `.seq` and `.zmx` read and write through
  backend/optics/io/lensfile.py. The header lists about 35 Code V
  commands, with zoom rows and SPS ODD (backend/optics/io/lensfile.py:1-56),
  and Zemax surface types STANDARD, EVENASPH, PARAXIAL and COORDBRK only
  (backend/optics/io/lensfile.py:52). Q, Zernike, XY, diffractive and
  toroid surfaces are written as their base conic with a warning
  (backend/tests/test_surface_types.py:916-932).
- **A second, legacy Code V/Zemax writer.** `optics.io.codev` and
  `optics.io.zemax` (backend/optics/io/codev.py:1-25,
  backend/optics/io/zemax.py:1-25) are still exported
  (backend/optics/io/\_\_init\_\_.py:2-3) and serve `/api/export`
  (backend/api/main.py:2018-2040).
- **CAD export.** STEP AP214 solids and IGES 5.3 surfaces of revolution;
  surfaces that are not rotationally symmetric are left out
  (backend/optics/io/cad_export.py:1-20).
- **Drawings and reports.** ISO 10110 element drawings
  (backend/optics/io/element_drawing.py:1-20), a BOM
  (backend/optics/io/bom.py:1-12) and a design report
  (backend/optics/lens_report.py).
- **Scripting.** A `kestrova.Lens` Python API
  (backend/kestrova/\_\_init\_\_.py:57-352) and a script console that runs
  each script in its own process (backend/api/main.py:1401-1413).

### Materials

- **820 vendor glasses** (SCHOTT, OHARA, HOYA, CDGM) plus 18 literature
  materials (README.md:56-58, 135-141). They are built from vendor
  spreadsheets by backend/tools/build_glass_catalog.py:1-16.
- **No way to import a user's own catalogue.** There is no AGF or
  private-catalogue loader; `load_vendor_data` overrides only
  availability and price (backend/optics/glass_catalog.py:258-269).

### Modules not connected to the prescription

These modules never reference `LensData` (confirmed by search; this
agrees with ROADMAP.md:45-48):

- `nsc/`: non-sequential tracing of spheres, cylinders, boxes and
  lenses, as a per-ray recursive Python loop
  (backend/optics/nsc/system.py:195-237,
  backend/optics/nsc/tracer.py:25-60);
- `grin/`;
- `physical/fiber.py` and `physical/diffraction.py`;
- `wavefront.py`;
- `nonsequential.py` (BRDF stray light, PST, narcissus;
  backend/optics/nonsequential.py:63-201).

They are reachable through `/api/nsc/trace`, `/api/analyze/straylight`
and `/api/analyze/pst` (backend/api/main.py:1753, 1805, 2127). Three
legacy modules survive only for their tests and public exports
(ROADMAP.md:60-62).

### Where docs and code disagree

| Topic               | Docs                                                                                                             | Code                                                                                                                                                                                                                                                                    | Note                                                                          |
| ------------------- | ---------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------- |
| Lens files          | "`.seq` and `.zmx`: open and save" (README.md:110-111)                                                           | Glass codes, older catalogue names and aperture qualifiers were unread (ROADMAP.md:104-107). `.zmx` takes four surface types (lensfile.py:52)                                                                                                                           | README overstates import                                                      |
| Validation          | "Every result is checked against an independent reference ... never against the engine itself" (README.md:18-20) | Regression snapshots are the engine's own output (test_corpus_regression.py:4). "Exact Monte Carlo", listed as a reference (TESTING.md:12), is Kestrova checking Kestrova (tolerancing.py:35-36). FFT against Hopkins is two Kestrova methods (test_mtf_analysis.py:12) | Agrees with TESTING.md's stated exception, not with README's absolute wording |
| Coverage            | "about 86% now" (TESTING.md:27-28)                                                                               | CI comment: "current coverage (80.6%)", gate 80 (.github/workflows/test.yml:39-45)                                                                                                                                                                                      | One of them is stale                                                          |
| Two Code V writers  | ROADMAP Phase 1 retires legacy modules (ROADMAP.md:55-59)                                                        | Legacy `io.codev` still serves `/api/export` (main.py:2018) beside `io.lensfile`                                                                                                                                                                                        | Two `.seq` writers can give different files for one design _(inference)_      |
| Code V feature list | "from general knowledge ... check option names" (ROADMAP.md:15-18)                                               | n/a                                                                                                                                                                                                                                                                     | This note checks several against the CODE V help (below)                      |

---

## Gap analysis

Status key: **done**, **partial** or **missing**. Sources in brackets
are listed under Sources.

### 1. Sequential surfaces and geometry

| Capability                          | Kestrova                                                               | CODE V / OpticStudio                                                                                                                                                            | Gap                                                                              |
| ----------------------------------- | ---------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------- |
| Spheres, conics, even/odd aspheres  | done (lens_data.py:76-80)                                              | CODE V standard types and SPS ODD [CV 3720, CV 3122]; OpticStudio Even/Odd/Extended Asphere [OS-SURF]                                                                           | none                                                                             |
| Q-type aspheres                     | done (Qbfs/Qcon, lens_data.py:209)                                     | CODE V SPS QBF/QCN [CV 3698, CV 3699]                                                                                                                                           | none in model; not written to `.seq` (test_surface_types.py:916-932)             |
| Freeforms                           | partial: Zernike to Z37, XY to order 10, toroid (lens_data.py:96-103)  | OpticStudio has 25 freeform types incl. Chebyshev, Q-Type Freeform, NURBS, Grid Sag [OS-SURF]; CODE V has anamorphic asphere, splines, user-defined surfaces [CV 3122, CV 3720] | biconic/anamorphic, grid sag, user-defined surfaces missing (ROADMAP.md:124-125) |
| Gratings, diffractives              | partial: rotationally symmetric phase only (lens_data.py:104-105)      | OpticStudio has 19 diffractive types incl. linear, VLS, elliptical gratings, holograms [OS-SURF]; CODE V HOE [CV 3122]                                                          | linear/VLS gratings, HOE construction missing                                    |
| GRIN                                | missing in prescription (`grin/` unconnected)                          | OpticStudio has 12 GRIN types [OS-SURF]; CODE V GRIN facilities and private GRIN catalogue [CV 3623, CV 2072]                                                                   | large                                                                            |
| Fresnel, lenslet, user-defined      | missing                                                                | both [OS-SURF, CV 3720]                                                                                                                                                         | medium                                                                           |
| Decenters                           | partial: coordinate breaks, two rotation orders (lens_data.py:253-259) | CODE V: basic, DAR, RET, REV, BEN [CV 3817]; OpticStudio Coordinate Break, Tilted [OS-SURF]                                                                                     | decenter-and-return and bend missing (ROADMAP.md:127)                            |
| Non-sequential ranges inside a lens | missing                                                                | CODE V NSS ranges, roof prisms, corner cubes [CV 3514, CV 3833]; OpticStudio Non-sequential Component surface [OS-SURF]                                                         | large (ROADMAP.md:128)                                                           |

### 2. Aperture, fields, wavelengths, configurations

| Capability                  | Kestrova                                                                        | CODE V / OpticStudio                                                                           | Gap                                                                        |
| --------------------------- | ------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------- |
| Pupil specification         | partial: EPD or stop size (lens_data.py:557-560)                                | CODE V EPD, NAO, NA, FNO [CV 3767]                                                             | add FNO/NA/NAO; small                                                      |
| Field types                 | partial: object height, angle (tangent), paraxial image height (fields.py:4-11) | CODE V also real image height; OpticStudio 80+ deg fisheyes _(general knowledge, not checked)_ | fields of 90 degrees or more (ROADMAP.md:83-87)                            |
| Vignetting factors, weights | done (fields.py, test_fields.py:11)                                             | CODE V VUY/VLY; OpticStudio VDX/VCX (lensfile.py:56-57)                                        | none                                                                       |
| Zoom / multi-configuration  | done for lens data (lens_data.py:446, 721-800)                                  | CODE V ZOO; OpticStudio multi-configuration operands [OS-MCE]                                  | tolerancing and `.zmx` export are single-configuration (ROADMAP.md:28, 33) |

### 3. Image-quality analysis

| Capability                                 | Kestrova                                                                            | CODE V / OpticStudio                                                                                                   | Gap                                                                |
| ------------------------------------------ | ----------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------ |
| Spot, ray fans, OPD, field curves          | done (analysis.py:170, raytrace.py:2244, high_order.py:281)                         | both                                                                                                                   | none                                                               |
| Diffraction MTF                            | done: FFT and Hopkins (mtf_analysis.py:1-17)                                        | both; OpticStudio also Huygens MTF [OS-HUYMTF]                                                                         | Huygens MTF; geometric MTF missing (no match in optics/)           |
| PSF, encircled/ensquared energy, Strehl    | done: FFT (image_quality.py:1-14)                                                   | CODE V PSF [CV 3064]; OpticStudio FFT and Huygens PSF; Huygens "accounts for local tilt" of the image surface [OS-HUY] | Huygens PSF missing (ROADMAP.md:136)                               |
| Distortion, F-theta, relative illumination | done (image_quality.py:15-25, illumination.py:1-18)                                 | both                                                                                                                   | distortion grid, footprint, line spread missing (ROADMAP.md:96-97) |
| Zernike, interferogram                     | done for the component model (wavefront.py:1-11; not on LensData, ROADMAP.md:45-48) | both                                                                                                                   | connect to the lens                                                |
| Image simulation                           | done (imaging.py:1-15)                                                              | OpticStudio Image Simulation [OS-IMS]                                                                                  | none at this level                                                 |
| Polarization                               | done: PRT, Jones pupil maps (polarization_trace.py:1-20)                            | CODE V POL with diattenuation and retardance [CV 3644]; Huygens PSF with polarization [OS-HUY]                         | vector PSF with coating apodization (ROADMAP.md:135)               |
| Beam propagation, fiber coupling           | partial: paraxial Gaussian only (physical/gaussian.py:1-2)                          | CODE V BSP and coupling efficiency [CV 135, CV 4662]; OpticStudio POP with fiber coupling [OS-POP]                     | large (ROADMAP.md:137-138)                                         |

### 4. Optimization

| Capability                       | Kestrova                                         | CODE V / OpticStudio                                                                                                                                             | Gap                                                                        |
| -------------------------------- | ------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------- |
| Local DLS with exact constraints | done (lens_optimize.py:1-20)                     | CODE V DLS with Lagrange-multiplier constraints [KS-CV]; OpticStudio DLS and Orthogonal Descent [OS-TOL]                                                         | none in method                                                             |
| Operand breadth                  | partial: 19 kinds (lens_data.py:341-361)         | OpticStudio about 400 operands: REAX/REAY/RANG at any surface, MTFT/MTHT, ZERN, ZPLM, UDOC [OS-OPS]                                                              | large: any-ray operands, MTF, Zernike, user-defined (ROADMAP.md:88-91)     |
| MTF-based merit                  | missing                                          | CODE V MTF error function [CV 4559]; OpticStudio MTF operands [OS-OPS]                                                                                           | large                                                                      |
| Derivatives                      | finite differences (lens_optimize.py:7)          | not checked                                                                                                                                                      | analytic or batched derivatives would speed all optimization _(inference)_ |
| Global                           | partial: Sobol multi-start (global_lens.py:1-12) | CODE V Global Synthesis explores "solution space for new configurations" from nearly arbitrary starts [CV 4547]; OpticStudio Global Search plus Hammer [OS-GLOB] | ROADMAP Phase 3 (ROADMAP.md:113-120)                                       |
| Desensitization                  | done (lens_data.py:494-510)                      | CODE V SAB [KS-CV]                                                                                                                                               | none in concept                                                            |
| Glass substitution               | done (glass_expert.py:47)                        | CODE V Glass Expert [KS-CV]; OpticStudio glass substitution via global search [OS-GLOB]                                                                          | none in concept                                                            |

### 5. Tolerancing

| Capability          | Kestrova                                              | CODE V / OpticStudio                                                                                                                                                                                                                                                   | Gap                                                        |
| ------------------- | ----------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------- |
| Tolerance types     | partial: 13 types (tolerancing.py:53-67)              | CODE V also conic and asphere-term deltas (DAK, DAA..DAJ), irregularity (IRR, CYN, CYD), index homogeneity (HOM, AXG, RAG), TIR wedge [CV 5711, CV 5778]; OpticStudio 46 operands incl. ISO 10110 ISOA-ISOD, TEZI Zernike irregularity, coating tolerances [OS-TOLOPS] | large (ROADMAP.md:92-93)                                   |
| Metrics             | partial: RMS wavefront only (tolerancing.py:23)       | CODE V TOR: RMS wavefront, diffraction MTF, fiber coupling, PDL, Zernike, plus distortion output [CV 3110, CV 5748]; OpticStudio: RMS spot, wavefront, merit function, MTF, boresight, user script [OS-TOL]                                                            | large (ROADMAP.md:94-95)                                   |
| Cross terms         | missing (tolerancing.py:31)                           | CODE V TOR "tolerance cross-terms included" [CV 3110]                                                                                                                                                                                                                  | medium; affects the predicted yield                        |
| Inverse sensitivity | done (tolerancing.py:579)                             | both [CV 5665, OS-TOL]                                                                                                                                                                                                                                                 | OpticStudio's per-field/per-configuration limits [OS-TOL]  |
| Monte Carlo         | done: exact with re-compensation (tolerancing.py:624) | CODE V TOLMONTE with user metrics [CV 3110]; OpticStudio Monte Carlo with normal/uniform/parabolic statistics [OS-TOL]                                                                                                                                                 | user-defined metric, as-built file output (ROADMAP.md:149) |
| Compensators        | partial: back focus, thicknesses (tolerancing.py:127) | OpticStudio "Optimize All" or paraxial focus [OS-TOL]; CODE V any variable _(not checked)_                                                                                                                                                                             | tilt/decenter compensators missing                         |
| Multi-configuration | missing                                               | CODE V tolerances "for all zoom positions" [CV 5711]                                                                                                                                                                                                                   | medium                                                     |

### 6. Materials

| Capability                   | Kestrova                                                                             | CODE V / OpticStudio                                                                                                      | Gap                                                         |
| ---------------------------- | ------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------- |
| Vendor catalogues            | partial: 4 vendors, 820 glasses (README.md:56, 135-141)                              | The local CODE V 2025.03 glass index holds 3,156 glasses in 20 catalogues incl. SUMITA, HIKARI, NHG, CORNING [CV-GLASS]   | add vendors (Sumita, Hikari, NHG) and IR/crystal catalogues |
| User/private catalogues      | missing (glass_catalog.py:258-269 covers availability only)                          | CODE V private catalogue, regular, melt-fit and GRIN [CV 3601, CV 2073, CV 2072]; OpticStudio AGF text catalogues [OS-FT] | medium; needed for in-house melts                           |
| CODE V glass codes `611.572` | missing (ROADMAP.md:104-106); uncommitted work maps SPECIAL names (lensfile.py diff) | CODE V six-digit glass codes _(from ROADMAP.md, not checked in the manual here)_                                          | small                                                       |
| Thermal data                 | done: dn/dT, CTE (environment.py:1-20)                                               | CODE V Multi-Environment Coupling [KS-CV, CV 3447]                                                                        | mounting and stress coupling out of scope _(inference)_     |

### 7. Interchange and manufacturing output

| Capability            | Kestrova                                                                                                                                  | CODE V / OpticStudio                                                                                                     | Gap                                                                                   |
| --------------------- | ----------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------- |
| Code V `.seq`         | partial: about 35 commands, zoom, full precision (lensfile.py:20-30)                                                                      | CODE V is the format owner; OpticStudio ships a SEQ-to-ZMX converter for "basic to moderately complex files" [OS-CV2ZOS] | read the rest of the `.seq` syntax (ROADMAP.md:104-107)                               |
| Zemax `.zmx`          | partial: 4 surface types, configuration 1 (lensfile.py:52, ROADMAP.md:33)                                                                 | OpticStudio warns "new features may not be supported in the ZMX file" [OS-FT]; ZAR archives [OS-FT]                      | multi-configuration, more types, ZAR; `.zos` undocumented _(no primary source found)_ |
| Native file format    | partial: lens JSON in SQLite (backend/persistence.py:57-69) with no schema version (no `version` field in LensData, lens_data.py:542-600) | OpticStudio `.zmx` plain text [OS-FT]; CODE V `.len` and `.seq` [CV 3110]                                                | add a versioned, documented project file                                              |
| CAD export            | partial: rotationally symmetric STEP/IGES (cad_export.py:1-20)                                                                            | CODE V CXP to SAT, STEP, IGES [CV 679]; CAD import [CV 3569]; OpticStudio dynamic CAD links in Premium [SN-OS]           | freeforms and decentred parts; CAD import into the lens                               |
| ISO 10110 drawings    | done (element_drawing.py:1-20)                                                                                                            | OpticStudio ISO-10110 tolerance operands [OS-TOLOPS]                                                                     | irregularity codes print "—" (element_drawing.py:18-20)                               |
| Test-plate fitting    | missing (ROADMAP.md:145)                                                                                                                  | CODE V TES [CV 716]                                                                                                      | medium                                                                                |
| Measured surface data | missing (ROADMAP.md:148)                                                                                                                  | CODE V INT interferogram deformations [CV 3493]                                                                          | medium                                                                                |

### 8. Non-sequential and stray light

| Capability   | Kestrova                                                                           | CODE V / OpticStudio                                                                                            | Gap                          |
| ------------ | ---------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------- | ---------------------------- |
| Ghosts       | done: exact double bounce with coatings (ghost_trace.py:1-17)                      | OpticStudio "Advanced Stray Light and Ghost Image Analysis", Premium tier [SN-OS]                               | none for double bounce       |
| Full NSC     | prototype: primitives, Python per-ray recursion, unconnected (nsc/tracer.py:25-60) | OpticStudio "Non-Sequential Imaging Design" in Premium/Enterprise [SN-OS]; NSC tolerancing operands [OS-TOLOPS] | very large; a scope decision |
| Scatter, PST | prototype on the component model (nonsequential.py:63-201)                         | OpticStudio stray-light tools [SN-OS]                                                                           | large                        |

### 9. Scripting, performance, product

| Capability    | Kestrova                                                                                                                           | CODE V / OpticStudio                                                                                                                                   | Gap                                                                                               |
| ------------- | ---------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------- |
| Scripting API | done: Python `kestrova.Lens` (kestrova/\_\_init\_\_.py:57-352)                                                                     | CODE V COM API for VBA, C++, Python, MATLAB [CV 1] and a macro language [CV 4243]; OpticStudio ZOS-API with C#, C++, MATLAB, Python templates [OS-API] | no headless CLI or batch runner documented; console runs a fresh process each run (ROADMAP.md:34) |
| Trace speed   | partial: Numba kernel optional, absent on Intel Mac (requirements.txt:7)                                                           | OpticStudio "High-speed" tracing, HPC add-on [SN-OS]                                                                                                   | ship the kernel everywhere; GPU optional _(inference)_                                            |
| Installers    | partial: Windows NSIS, macOS dmg in CI (desktop.yml:36-45); Linux target configured (desktop-app/package.json:75-76) but not built | commercial installers                                                                                                                                  | no Linux build, no auto-update (no updater in desktop-app/electron)                               |
| Signing       | partial: optional, from secrets (desktop.yml:7-18)                                                                                 | n/a                                                                                                                                                    | unsigned builds warn on Windows and macOS _(inference)_                                           |
| Licensing     | Apache-2.0 (README.md:234-236)                                                                                                     | commercial; OpticStudio Professional/Premium/Enterprise tiers [SN-OS]                                                                                  | a strength for adoption _(inference)_                                                             |

### 10. Open-source peers (for orientation)

| Peer       | Notable for Kestrova                                                                                                                                                                                    | Source |
| ---------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------ |
| ray-optics | reads Zemax `.zmx`/`.zar` and CODE V `.seq`; already Kestrova's independent check (backend/tests/test_reference_lenses.py:7)                                                                            | [RO]   |
| Optiland   | MIT; NumPy/Numba or PyTorch with "end-to-end differentiability"; imports Zemax, CODE V and OSLO files; Monte Carlo and sensitivity tolerancing with compensators; validation tables only on its roadmap | [OPT]  |
| KrakenOS   | GPL-3.0; sequential and non-sequential; STL solids; Zernike wavefront analysis; no validation claims on its README                                                                                      | [KOS]  |

Kestrova's distinctive strengths among these are its citation-backed
validation tests and its exact-constraint DLS with tolerance
desensitization _(inference from the sources above)_. Optiland's
autodiff backend is the main idea worth borrowing for derivatives.

---

## Engineering maturity

- **Tests.** About 1,139 `def test_` functions in backend/tests (counted
  with grep; parametrization brings TESTING.md's "about 1,500",
  TESTING.md:22-25). CI runs Linux (Python 3.11 and 3.12), Windows and
  macOS (.github/workflows/test.yml:15-20) with an 80% coverage gate on
  `optics/` (.github/workflows/test.yml:45).
- **Independent references are real but narrow.** They are:
  - ray-optics output for the Geiser triplet
    (backend/tests/test_reference_lenses.py:7-11, 74);
  - patent-stated focal length, back focus, exit pupil and length for
    eight patents (backend/tests/test_corpus_published.py:1-11);
  - closed forms for Airy, MTF and defocus
    (backend/tests/test_mtf_analysis.py:1-16,
    backend/tests/test_scientific_validation.py:1-12);
  - analytic plate, decenter and fold checks for tolerancing
    (backend/tests/test_tolerancing.py:1-15).

  No test compares MTF, PSF, tolerance sensitivity or optimization
  results with another program. The corpus layer for those is regression
  only (backend/tests/test_corpus_regression.py:1-12). This is the
  single largest trust gap for professional users _(inference)_.

- **Prototype modules are tested shallowly.** test_nsc.py starts with
  vector-arithmetic unit tests (backend/tests/test_nsc.py:20-30), and
  test_grin.py checks profile values (backend/tests/test_grin.py:19-30).
  Neither is validated against references.
- **Lint is weak.** flake8 selects only syntax and undefined-name errors
  (`E9,F63,F7,F82`), and mypy runs without strict options
  (.github/workflows/lint.yml:25-37).
- **Error handling.** Lens files report everything they do not carry
  instead of dropping it silently (backend/optics/io/lensfile.py:8-13),
  which suits professional use. The API has 8 broad
  `except Exception` handlers (backend/api/main.py:1792, 1833, 1884,
  1950, 2062, 2218, 2382, 2451). `/api/nsc/trace` is an `async def`
  running CPU-bound work (backend/api/main.py:2127-2128), which blocks
  the server's event loop while it runs _(inference)_.
- **Reproducibility.** Runtime requirements use `>=` lower bounds only,
  and pytest is among them (backend/requirements.txt:1-12). Results can
  move with an upgrade of NumPy, SciPy or Numba; the snapshot
  tolerances absorb only round-off
  (backend/tests/test_corpus_regression.py:13-15). Pinned lock files for
  releases would help _(inference)_.
- **Releases.** Tags v0.3.0 to v0.5.0 (`git tag`) match CHANGELOG.md:46,
  332 and 368. Versions agree across the engine, frontend and desktop
  app (backend/optics/\_\_init\_\_.py:45, frontend/package.json:3,
  desktop-app/package.json:3).
- **Accessibility.** 21 frontend source files use `aria-` attributes
  (counted with grep). No accessibility testing was found in CI
  (.github/workflows/lint.yml, test.yml). Not assessed further.

---

## Recommended roadmap

Sizes: S is days, M is weeks, L is months, for one developer
_(inference)_.

### Phase A: trust (now to about three months)

| #   | Step                                                                                                                                                                                                                              | Why a professional cares                      | Size | Depends on                | vs ROADMAP.md                                                         |
| --- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------- | ---- | ------------------------- | --------------------------------------------------------------------- |
| A1  | Finish reading `.seq`: aperture qualifiers `CIR EDG`, `OBS` (material names done in the working tree), tested on hand-written and Kestrova-written files                                                                          | first contact is opening an existing design   | M    | uncommitted lensfile work | agrees (ROADMAP.md:104-107)                                           |
| A2  | Independent reference harness (revised from a CODE V harness, which the EULA bars): closed forms; ray-optics and Optiland run on Kestrova's own lens files, results committed with tool versions; about 25 expired-patent designs | independent proof of accuracy                 | L    | none                      | promotes "Throughout: validation" (ROADMAP.md:154-158) to first place |
| A3  | Publish a validation report (tables of Kestrova against closed forms, ray-optics, Optiland and patents) in docs and each release                                                                                                  | buyers and reviewers ask for it _(inference)_ | S    | A2                        | new                                                                   |
| A4  | Retire the legacy `io.codev`/`io.zemax` writers; route `/api/export` through `io.lensfile`                                                                                                                                        | one file per design                           | S    | none                      | agrees (ROADMAP.md:55-62)                                             |
| A5  | Versioned native project file (`.kestrova` JSON with `format_version`, a migration test per version)                                                                                                                              | files must open in later releases             | S-M  | none                      | new                                                                   |
| A6  | Fix doc drift: README file-format and validation wording, TESTING.md coverage                                                                                                                                                     | trust in docs                                 | S    | none                      | new                                                                   |

### Phase B: everyday design parity (about three to nine months)

| #   | Step                                                                                                                                                                            | Why                                                    | Size | Depends on     | vs ROADMAP.md                                    |
| --- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------ | ---- | -------------- | ------------------------------------------------ |
| B1  | Pupil by FNO/NA/NAO; fields of 90 degrees or more; real image height fields                                                                                                     | common specs for camera, microscope and fisheye lenses | M    | none           | fields agree (ROADMAP.md:83-87); pupil types new |
| B2  | Operands: any ray datum at any surface, MTF, Zernike, user Python operands                                                                                                      | real merit functions need them                         | M    | none           | agrees (ROADMAP.md:88-91)                        |
| B3  | Faster derivatives (analytic paraxial, batched rays per variable, or autodiff as in Optiland [OPT])                                                                             | DLS time scales with variables x traces                | M-L  | B2             | new                                              |
| B4  | Tolerancing: cross terms; MTF, distortion and boresight metrics; conic/asphere, irregularity (ISO 10110 3/), wedge, homogeneity; tilt/decenter compensators; all configurations | yield prediction is what a shop prices on              | L    | A2 to validate | agrees and extends (ROADMAP.md:92-95)            |
| B5  | Analyses on LensData: footprint, line spread, distortion grid, Zernike across field, fifth order; port `wavefront.py`                                                           | standard report plots                                  | M    | none           | agrees (ROADMAP.md:96-97)                        |
| B6  | Private glass catalogues (AGF import, user nd/vd/dispersion) and more vendors                                                                                                   | in-house and melt data                                 | M    | none           | new                                              |
| B7  | Decenter-and-return and bend                                                                                                                                                    | tilted and folded systems                              | M    | none           | agrees (ROADMAP.md:127)                          |
| B8  | `.zmx`: multi-configuration, Q, Zernike, XY, toroid (biconic) surfaces                                                                                                          | moving designs to OpticStudio users                    | M    | B7 for tilts   | agrees (ROADMAP.md:107-108)                      |

### Phase C: breadth (about nine to twenty-four months)

| #   | Step                                                                                                     | Why                                             | Size   | Depends on     | vs ROADMAP.md                                                    |
| --- | -------------------------------------------------------------------------------------------------------- | ----------------------------------------------- | ------ | -------------- | ---------------------------------------------------------------- |
| C1  | Global search beyond multi-start; benchmark on published problems                                        | finds new forms                                 | L      | B3             | agrees (ROADMAP.md:113-120)                                      |
| C2  | Huygens PSF/MTF on tilted image surfaces; vector PSF                                                     | high-NA and tilted sensors                      | M-L    | none           | agrees (ROADMAP.md:135-136)                                      |
| C3  | Beam propagation and fiber coupling through the real lens                                                | photonics users                                 | L      | C2             | agrees (ROADMAP.md:137-138)                                      |
| C4  | Biconic/anamorphic, linear/VLS gratings, Fresnel, user-defined surfaces; GRIN in the prescription        | spectrometers, AR/HUD, endoscopes               | L      | none           | agrees (ROADMAP.md:124-126)                                      |
| C5  | Manufacturing: test-plate fitting, INT surface maps, cam curves, as-built Monte Carlo files              | shop hand-off                                   | M-L    | B4             | agrees (ROADMAP.md:143-152)                                      |
| C6  | Non-sequential: either connect `nsc/` to the lens (NS ranges, compiled tracing, validation) or remove it | prism and stray-light work, or less to maintain | L or S | scope decision | ROADMAP plans NS ranges (ROADMAP.md:128); removal would conflict |

### Phase D: product (in parallel)

| #   | Step                                                                                                                | Why                                         | Size |
| --- | ------------------------------------------------------------------------------------------------------------------- | ------------------------------------------- | ---- |
| D1  | Compiled trace on every platform (an Intel Mac build of llvmlite, or a non-Numba kernel)                            | 43 s against 7.6 h (ROADMAP.md:74-79)       | M    |
| D2  | Signed installers by default; Linux AppImage in CI; auto-update                                                     | install trust, easy updates                 | S-M  |
| D3  | Pinned dependency lock for release builds                                                                           | reproducible results                        | S    |
| D4  | Stronger lint (full flake8, stricter mypy on `optics/`); a run-off-the-event-loop fix for CPU-bound async endpoints | fewer latent bugs                           | S    |
| D5  | Accessibility audit of the Lens Data Editor (keyboard-only editing, screen-reader labels)                           | some organisations require it _(inference)_ | M    |

---

## CODE V licence

Read after the first draft. Keysight's Software End-User License
Agreement, document 5991-3402, published May 1, 2025 [KS-EULA], governs
CODE V. Its English text says:

- §2: "Software" includes its documentation and data, as well as the
  programs.
- §3: the licence is for internal business use.
- §4.4: the software may not be used to develop a product whose
  principal purpose, as Keysight reasonably determines, is to compete
  with it or perform the same or similar functions. The results of any
  competitive analysis of it may not be disclosed to a third party. It
  may not be used as training or prompt input to a generative AI program.
- §4.5: no part of it may be redistributed.
- §20: a separate signed agreement with Keysight takes precedence over
  conflicting terms.

The local CODE V installation ships no licence text; its notices point
to this online EULA. Kestrova performs the same functions as CODE V, so
the maintainer decided not to use CODE V output, sample lenses or sample
pass counts in Kestrova's development unless Keysight gives written
permission (ROADMAP.md, "CODE V and validation"). This is a reading of
the text, not legal advice.

## Open questions for the maintainer

All seven were decided in December 2026; see ROADMAP.md, "Decisions". In
short: imaging-lens designers first; non-sequential archived; validation
from independent references, not CODE V; `.zmx` reading first-class and
a versioned project format; free and open source with basic signing;
Windows and Apple Silicon first-class, Linux in CI, Intel Macs
unsupported; the precision thresholds in ROADMAP.md, Phase A. The
questions as first asked:

1. **Target users.**
   - Camera and imaging-lens designers, where Phases A and B suffice?
   - Or also illumination, AR/HUD and stray-light engineers, which needs
     full non-sequential?

   This decides C4 and C6.

2. **Non-sequential.** Is it in or out of scope? Should the `nsc/` and
   `nonsequential.py` prototypes be finished or deleted?
3. **Validation data.** Can CODE V outputs be stored in a public
   Apache-2.0 repository? CODE V's licence terms may restrict publishing
   its results or sample lenses. Check them before committing reference
   files _(inference; terms not read)_.
4. **File formats.** Should `.zmx` be a first-class format, kept at
   parity with `.seq`, or best effort? Should Kestrova define its own
   documented text format?
5. **Business model.** Will Kestrova stay free and community-supported,
   or offer paid support or signed builds? This decides how much to
   invest in installers, signing and support (Phase D).
6. **Platform priorities.** Are Intel Macs and Linux supported targets?
   This decides D1 and D2.
7. **Precision policy.** What accuracy should Kestrova promise against
   CODE V for each quantity (for example 1e-6 relative on EFL, 1e-3
   waves on OPD, 0.01 on MTF)? A2's pass criteria need numbers.

---

## Sources

### Kestrova files (repository paths)

- README.md, ROADMAP.md, CHANGELOG.md, TESTING.md
- backend/optics/lens_data.py, raytrace.py, \_fasttrace.py,
  lens_optimize.py, global_lens.py, glass_expert.py, merit.py,
  tolerancing.py, mtf_analysis.py, image_quality.py, imaging.py,
  fields.py, illumination.py, wavefront.py, polarization_trace.py,
  ghost_trace.py, environment.py, nonsequential.py, glass_catalog.py,
  materials.py, high_order.py, analysis.py, physical/gaussian.py,
  nsc/system.py, nsc/tracer.py, \_\_init\_\_.py
- backend/optics/io/lensfile.py (committed, plus the uncommitted
  working-tree diff), codev.py, zemax.py, cad_export.py,
  element_drawing.py, bom.py, \_\_init\_\_.py
- backend/api/main.py, backend/kestrova/\_\_init\_\_.py,
  backend/persistence.py, backend/requirements.txt,
  backend/tools/build_glass_catalog.py
- backend/tests/test_corpus_regression.py, test_corpus_published.py,
  test_reference_lenses.py, test_mtf_analysis.py, test_tolerancing.py,
  test_scientific_validation.py, test_global_lens.py,
  test_surface_types.py, test_fields.py, test_nsc.py, test_grin.py
- .github/workflows/test.yml, lint.yml, desktop.yml;
  desktop-app/package.json; frontend/package.json

### CODE V 2025.03 help (local codev-mcp manual index; page id, section, title)

Pages read in full or in part:

- CV 1, api: "Chapter 1 Overview"
- CV 3110, introug: "Other Tolerance Analysis Features"
- CV 3122, introug: "Non-Rotationally Symmetric Surfaces"
- CV 3514, lens_system: "What You Need to Know About Non-Sequential
  Elements"
- CV 3720, lens_system: "Chapter 5 Defining Standard Surface Types"
- CV 4547, optimization: "Global Synthesis"
- CV 5711, tolerancing: "Single-Surface, Centered Tolerances"
- CV 5748, tolerancing: "Defining TOR Output"

Cited from the page title and search snippet only:

- CV 135, beam: "Chapter 3 Beam Synthesis Propagation (BSP)"
- CV 679, fab: "Chapter 6 CAD Export (CXP)"
- CV 716, fab: "Chapter 8 Test Plate Fitting (TES)"
- CV 2072 and CV 2073, hlp: "Private Catalog-Gradient Index" and
  "Private Catalog-Melt Fit"
- CV 3064, introug: "Point Spread Function (PSF)"
- CV 3447, lens_system: "Current Restrictions on Multi-Environment
  Coupling"
- CV 3493, lens_system: "Defining Interferometric Deformations"
- CV 3569, lens_system: "Importing CAD"
- CV 3601, lens_system: "Using Private Catalog Glasses"
- CV 3623, lens_system: "CODE V Facilities for Gradient Index Materials
  (GRIN) Calculations"
- CV 3644, lens_system: "Use of Polarization Ray Trace Information by
  CODE V"
- CV 3698 and CV 3699, lens_system: "Qcon Asphere (SPS QCN)" and "Qbfs
  Polynomial Asphere (SPS QBF)"
- CV 3767, lens_system: "Command/Control Summary: Pupil Specification"
- CV 3817, lens_system: "Types of Decentered Surfaces"
- CV 3833, lens_system: "Converting Sequential Surfaces to
  Non-Sequential Surfaces"
- CV 4243, macroplus: "Tolerancing Support Macros"
- CV 4559, optimization: "MTF Error Function Controls"
- CV 4662, photonics: "Calculating Coupling Efficiency from Beam
  Synthesis Propagation"
- CV 5665, tolerancing: "Control/Command Summary: TOR Tolerance Limits"
- CV 5778, tolerancing: "Tolerance Groups"

Not a manual page:

- CV-GLASS: the codev-mcp glass reference index built from the local
  CODE V 2025.03 installation, 3,156 glasses in 20 catalogues. It is
  derived from the install's own data.

### Vendor web pages

- KS-EULA: Keysight Software End-User License Agreement, 5991-3402,
  May 1, 2025, https://www.keysight.com/us/en/assets/ndx/9018-08224/exhibits/9018-08224.pdf
  (linked from http://www.keysight.com/find/sweula)
- KS-CV: Keysight, CODE V Optical Design Software,
  https://www.keysight.com/us/en/products/software/optical-solutions-software/optical-design-solutions/codev.html
  (https://www.synopsys.com/optical-solutions/codev.html redirects here)
- SN-OS: Synopsys/Ansys, Ansys Zemax OpticStudio,
  https://ansys.synopsys.com/products/optics/ansys-zemax-opticstudio
  (https://www.ansys.com/products/optics/ansys-zemax-opticstudio
  redirects here)
- OS-SURF: Sequential Surface Types by Category (2025 R2),
  https://ansyshelp.ansys.com/public/Views/Secured/Zemax/v252/en/OpticStudio_User_Guide/OpticStudio_Help/topics/Sequential_Surface_Types_by_Category.html
- OS-HUY: Huygens PSF,
  https://ansyshelp.ansys.com/public//Views/Secured/Zemax/v251/en/OpticStudio_User_Guide/OpticStudio_Help/topics/Huygens_PSF.html
- OS-HUYMTF: Huygens Surface MTF,
  https://ansyshelp.ansys.com/public/Views/Secured/Zemax/v251/en/OpticStudio_User_Guide/OpticStudio_Help/topics/Huygens_Surface_MTF.html
- OS-OPS: Optimization Operands (Alphabetically),
  https://ansyshelp.ansys.com/public/Views/Secured/Zemax/v251/en/OpticStudio_User_Guide/OpticStudio_Help/topics/Optimization_Operands_Alphabetically.html
- OS-TOL: Tolerancing,
  https://ansyshelp.ansys.com/public/Views/Secured/Zemax/v251/en/OpticStudio_User_Guide/OpticStudio_Help/topics/Tolerancing.html
- OS-TOLOPS: Tolerance Operands Summary Table,
  https://ansyshelp.ansys.com/public//Views/Secured/Zemax/v251/en/OpticStudio_User_Guide/OpticStudio_Help/topics/Tolerance_Operands_Summary_Table.html
- OS-GLOB: The Global Optimization Algorithm,
  https://ansyshelp.ansys.com/public/Views/Secured/Zemax/v251/en/OpticStudio_User_Guide/OpticStudio_Help/topics/The_Global_Optimization_Algorithm.html
- OS-POP: Physical Optics Propagation,
  https://ansyshelp.ansys.com/public/Views/Secured/Zemax/v251/en/OpticStudio_User_Guide/OpticStudio_Help/topics/Physical_Optics_Propagation.html
- OS-FT: File Types by Extension,
  https://ansyshelp.ansys.com/public/Views/Secured/Zemax/v251/en/OpticStudio_User_Guide/OpticStudio_Help/topics/OpticStudio_File_Types_by_Extension.html
- OS-CV2ZOS: Convert CODE V to OpticStudio,
  https://ansyshelp.ansys.com/public/////Views/Secured/Zemax/v25101/en/OpticStudio_User_Guide/OpticStudio_Help/topics/Convert_CODE_V_to_OpticStudio.html
- OS-API: ZOS Standalone Applications,
  https://ansyshelp.ansys.com/public/Views/Secured/Zemax/v251/en/OpticStudio_User_Guide/OpticStudio_Help/topics/ZOS_Standalone_Applications_Your_Application_Uses_ZOS.html
- OS-MCE: Multi-Configuration Operands,
  https://ansyshelp.ansys.com/public/Views/Secured/Zemax/v251/en/OpticStudio_User_Guide/OpticStudio_Help/topics/Multi_Configuration_Operands.html
  (search result only; not read in full)
- OS-IMS: Image Simulation,
  https://ansyshelp.ansys.com/public/Views/Secured/Zemax/v251/en/OpticStudio_User_Guide/OpticStudio_Help/topics/Image_Simulation.html
  (search result only; not read in full)

### Open-source peers

- RO: ray-optics documentation, https://ray-optics.readthedocs.io/en/latest/
- OPT: Optiland repository README, https://github.com/HarrisonKramer/optiland
  (now https://github.com/optiland/optiland)
- RO-LIC: ray-optics licence, BSD-3-Clause,
  https://github.com/mjhoptics/ray-optics/blob/master/LICENSE
- OPT-LIC: Optiland licence, MIT,
  https://github.com/optiland/optiland/blob/master/LICENSE
- KOS: KrakenOS repository README,
  https://github.com/Garchupiter/Kraken-Optical-Simulator

### Not reached or not found

- No primary source was found that describes OpticStudio's `.zos`
  format.
- CODE V's six-digit glass-code syntax was not checked in the manual;
  ROADMAP.md is the source here.
- The ray-optics landing page lists no surface types or optimization
  details. (Its licence was later confirmed from the repository:
  RO-LIC.)
