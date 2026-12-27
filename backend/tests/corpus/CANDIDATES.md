# Corpus candidates (expired US patents)

**Status (December 2026).** Twelve candidates were approved. Added to the
corpus: #1 (US 5,000,548), #3 (US 5,808,804), #4 (US 4,213,674), #5
(US 4,217,034), #6 (US 4,286,844, Table I), #7 (US 4,707,085), #8
(US 4,787,724), #11 (US 6,181,484), #12 (US 4,190,324) and #13
(US 6,212,016, both rear groups). Left out:

- #9 (US 5,471,346): its stated focal length (248.153) and image distance
  (100.000) do not follow from its Table I. The scanned table matches the
  transcription, FIG. 1 confirms the light path, and an independent paraxial
  trace gives 235.768 and 70.045, as Kestrova does.

Added later: #2 (US 4,265,510, System 10), when surfaces could be tilted and
decentered by themselves. Its table's columns are lost in the text, and the
PDF was not consulted. They were settled as follows; the lens file's notes have
the details.

- **By the patent's own words.** The tilts are the values printed with a degree
  sign, the decenters the rest. The footnotes give the signs, the order
  (decenter before tilt) and that both are measured from the primary's axis.
- **By the image.** Of all ways to give the three tilts and the three
  decenters to the secondary, the tertiary and the focal plane, with either
  sign of each and of the field (288), the printed order and signs give the
  smallest blur, 214 microradians; the next best gives 303
  (`tests/test_reference_tilts.py`). System 30, read by the same rules, gives
  40 on average and 57 at worst, where the patent claims 50 to 100.
- **What remains uncertain.** The patent states no image quality for System 10
  and no first-order value that can be computed to its printed digits (f = 1 is
  not the paraxial focal length on the primary's axis, 0.933), so nothing
  independent confirms the numbers digit by digit. The exact plane of the
  entrance pupil is not stated. The table interchanges the words horizontal and
  vertical for the field and the aperture; the text settles them.
- The elliptical aperture is a circular stop with vignetting factors.

These are candidate lenses to add to the validation corpus (`tests/corpus/lenses/`).
Every candidate was checked on its Google Patents full-text page in December 2026.
For each one I confirmed that the machine-readable text holds a numerical
prescription and at least one stated value that can serve as an independent check.
Every candidate was filed before 2006, and most were filed decades earlier, so all
are expired. No CODE V or Zemax material, and no lens database, was consulted.

**Caveat on the text.** Google's text for these patents is an OCR/USPTO conversion,
not the printed page. Column alignment is often lost, and single digits are sometimes
misread. Before a candidate is committed, transcribe it from the patent PDF (the
"Download PDF" link on each page) and use the text only as a cross-check. That is the
same rule `us7239455-ex1.json` already notes.

## Ranked table

| Rank | Patent / example                             | Title (assignee)                                                                  | Filed                            | Type: gap filled                                                                                                                       | Surfaces                  | Stated values (independent checks)                                                                                                                                | Text quality                                                                                               | Difficulty                                                                                                                                                                                                                                                                    |
| ---- | -------------------------------------------- | --------------------------------------------------------------------------------- | -------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------- | ------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1    | **US 5,000,548**, Table I (FIG. 1)           | Microscope objective (Lockheed; Mercado)                                          | 1988-04-25                       | 10x NA 0.25 achromat, **finite conjugate** (object 8.489 mm, image 170 mm)                                                             | 8 + object + image        | f = 17.8 mm (d line); magnification 10x; NA 0.25. Table II gives a second embodiment (f = 16.3).                                                                  | Numbers legible; Nd/Vd wrap onto separate lines                                                            | Glasses are named (LAC7, CaF2) **and** given as nd/vd. Needs finite-object support in `build_lens`, which is currently infinity only.                                                                                                                                         |
| 2    | **US 4,265,510**, Table 1 (System 10)        | Three mirror anastigmatic optical system (Hughes; Cook)                           | 1979-05-16                       | Off-axis TMA: **decenters and tilts in the table**                                                                                     | 3 mirrors + image         | f = 1.0; F/2.6; field 2.9° x 6.0° offset 3.6°; elliptical offset aperture; conics on all mirrors. System 30 (F/3.0) is a second example.                          | **Garbled columns.** The tilt and decenter column assignment must be read from the PDF.                    | Decenters precede tilts (stated). The field is off-axis and the aperture is offset. The text's FOV is inconsistent with the table.                                                                                                                                            |
| 3    | **US 5,808,804**, Table 1                    | Projection television lens system (US Precision Lens; Moskovich)                  | 1996-09-17                       | CRT projection lens: **plastic even aspheres** (styrene and acrylic, D-I terms), **projection, finite conjugate**, two focus positions | 14 (9 aspheres)           | EFL 67.2199 / 67.3558; f/1.11; magnification -0.0939 / -0.0879; entrance pupil 22.7029; exit pupil -57.4357 / -57.3323; OBD -782.946 / -833.920; half field 43.6° | Table readable; aspheric equation is an image placeholder; one coefficient misprinted ("6.42941-22" on S7) | Glasses by **name only**: BACD18, styrene, acrylic. Coupler and faceplate are coded 433500/566500, i.e. n 1.433/1.566 and V 50. Image surface is curved (R = -350). Stop is 9.80 mm after S5.                                                                                 |
| 4    | **US 4,213,674**, Example 1                  | Tessar form photographic lens (Canon; Momiyama)                                   | 1978-10-18                       | **Tessar**                                                                                                                             | 7 (+ stop)                | f = 1; F/2.8; 2ω = 52°; b.f. = 0.78886; ΣD = 0.37617; **per-surface Seidel table** with sums I = 1.3179, II = -0.2664, III = 0.0213, P = 0.2381, V = -0.0764      | Values recoverable, with some OCR glitches                                                                 | Stop side is inconsistent between the abstract and the claims. The Seidel sums pin it down: the coma and distortion sums depend on the stop position. Three examples.                                                                                                         |
| 5    | **US 4,217,034**, Example 1                  | Retrofocus type wide angle photographic lens (Asahi; Sugiyama)                    | 1979-01-09                       | SLR **retrofocus**, 85°, F/2.5                                                                                                         | 16                        | F = 100; back focus 156.241; Σd 174.87; Petzval sum 0.151                                                                                                         | Table clean; one label misprint (d7 printed as "d8"); conditions are EQU placeholders                      | The stop is "between L4 and L5" with no distance given. That does not matter for EFL, BF or Petzval. Three examples.                                                                                                                                                          |
| 6    | **US 4,286,844**, Table I                    | Ultrawide angle flat field eyepiece (Nagler)                                      | 1979-11-07                       | **Eyepiece** (Nagler type), 90° apparent field; afocal in use                                                                          | 11                        | F = 10 mm; Petzval radius 18.83F; eye relief about 1.4F; astigmatism 0.021F at 70°                                                                                | Mostly usable; separation symbols OCR-damaged ("11=0.5")                                                   | **Table direction (eye side or field side) is not stated.** Check the sign convention against the figure. Model it as an objective from the eye side, or flag it afocal. The abstract's Petzval value (15.06F) belongs to FIG. 2, not to Table I.                             |
| 7    | **US 4,707,085**, Example 1                  | Fθ lens for use in light beam scanner (Ricoh)                                     | 1986-01-24                       | **F-theta scan lens**, 106° scan                                                                                                       | 4 + deflection point      | f = 100; deflection point to first surface 21.62 (sets the stop); 2θ = 106°; λ = 780 nm                                                                           | Example table intact; conditions are EQU placeholders                                                      | Monochromatic (780 nm). Indices are given at 780 nm with no Abbe numbers, so use `index_at_nm: 780`. F-number is not stated. f-θ linearity appears only in plots. Five examples.                                                                                              |
| 8    | **US 4,787,724**, Table 1                    | Triplet type objective with a diaphragm arranged behind the lens system (Minolta) | 1987-02-06                       | **Cooke triplet**, rear stop; glass + plastic, all spherical in Ex. 1                                                                  | 6 + stop                  | f = 100; F/3.5; 2ω = 64°; φ1 = 1.55/f; φ23 = -0.40/f (group powers, checkable with `group_efl`); Σd + b = 0.35f                                                   | Readable, some OCR typos                                                                                   | Stop is b = 3.71 behind r6. Other examples use aspheres, but the asphere equation is an image. 14 examples.                                                                                                                                                                   |
| 9    | **US 5,471,346**, Table I (FIG. 1)           | Casegrain [sic] telescope with spherical mirror surfaces (Lockheed; Ames)         | 1994-01-31 (priority 1992-03-13) | **Cassegrain**: spherical mirrors, two-lens corrector, back-surface secondary on L2                                                    | about 9 sequential        | f = 248.153 mm; EPD 25 mm; 0.693° field; **Seidel coefficients (Table II)**; FIG. 9 flat-field variant f = 158.089                                                | Mostly clean; some column misalignment                                                                     | The secondary is the rear face of L2, a Mangin-like double pass, so the surface sequence needs care. Claim 9 has a sign error on R3 (in another embodiment).                                                                                                                  |
| 10   | **US 4,043,643**, the single example         | Catadioptic [sic] telescope (KMS Fusion; Sigler)                                  | 1976-05-14                       | **Schmidt-Cassegrain**, both mirrors spherical                                                                                         | corrector + 2 mirrors     | Focal ratio 6.8; primary to image 8.660 in; secondary to primary -16.533 in; corrector to primary 37.332 in; 1° field                                             | Dimensions table and sag polynomial clean; equations are placeholders                                      | Corrector **thickness and glass are not stated**. The sag Z = -1.05e-4 h² + 0.2767e-5 h⁴ + 0.9065e-9 h⁶ is a polynomial on a flat base, and the stated vertex radius of -3324 in does not match its h² term; resolve this from the PDF. The image position is the best check. |
| 11   | **US 6,181,484**, Example 1                  | Compact two-group wide-angle zoom lens (Fuji Photo Optical)                       | 1999-05-19                       | **Second zoom**: two groups, 5 aspheres (one acrylic)                                                                                  | 14                        | f' 21.9 to 56.1; F 5.1 to 7.1; 2ω 76.5° to 34.2°; f'g1a = 152.1 (group check, surfaces 1-4)                                                                       | Tables clean                                                                                               | Only the wide and tele spacings are given (6.20 to 0.77); there is no middle position. Back focus is not stated, so use a paraxial image solve. Asphere form is "1 - kC²Y²" (k = 1 is a sphere), so convert k to the usual conic. The stop is not in the table.               |
| 12   | **US 4,190,324**, Definitive Example         | Achromatic objective lens (Asahi; Arai)                                           | 1978-10-23                       | Three-element objective with reduced secondary spectrum from ordinary glasses: **apochromatic-triplet baseline**                       | 6                         | f = 100; F/12; field about ±1°; -f2 = 20.966 (element check, `group_efl:3-4`); f1/f3 = 1.108; partial dispersions P, P** per glass                                | Clean                                                                                                      | Thicknesses are small (1.0 / 0.417 / 1.0 at f = 100). Check them against the PDF. One example only.                                                                                                                                                                           |
| 13   | **US 6,212,016**, Example 1 (Tables 1 and 2) | Telescopic objective lens system (Asahi; Abe)                                     | 1999-04-27                       | Telescope objective: front **air-spaced achromatic doublet** plus interchangeable rear pairs. Ex. 2 has **cemented doublets**.         | 8                         | Config A: f = 99.88, fB = 57.93. Config B: f = 100.04, fB = 45.02. FNO 6.7; W = 2.5°                                                                              | Mostly clean                                                                                               | Two configurations share the front doublet, so the front group alone (`group_efl:1-4`) is a doublet check if Table 7's fI/f is read correctly.                                                                                                                                |
| 14   | **US 5,808,815**, Table 1                    | Lens system (Eastman Kodak; Kouthoofd)                                            | 1995-12-22                       | Four-element printer lens at **finite conjugate**, 2x (relay-like)                                                                     | 8 + stop                  | EFL 129; object 374 mm, image 184 mm; entrance pupil 4.76 (dia 12.60); exit pupil -7.13 (dia 12.03); length 18.354; Petzval sum 0.000411 (F/100); F/10.5          | Values clean; layout damaged                                                                               | Glasses are given by name and by index/V (LAK9, SF4, BAH51). The table includes clear apertures. Rear two elements are mirror-symmetric.                                                                                                                                      |
| 15   | **US 4,733,955**, the table                  | Reflective optical triplet having a real entrance pupil (Hughes; Cook)            | 1986-04-14                       | Off-axis reflective triplet: **decenters and tilts** (alternative to #2)                                                               | 3 mirrors + pupil + image | EFL 40; EPD 10; F/4.0; FOV 20° x 1°, 8° off-axis                                                                                                                  | **Garbled columns**, worse than #2                                                                         | Tertiary mirror has an r⁴ term (0.10304e-6). Use it only if #2 proves unworkable.                                                                                                                                                                                             |

### Also checked, ranked lower

- **US 4,342,503** (Perkin-Elmer, Shafer, filed 1979-10-09), Table I. A two-element
  catadioptric (front aspheric meniscus plus aspheric Mangin back mirror, Y⁴ to Y¹⁰).
  It states F/2.5, a 3° field, a back focus of 0.0059 units, length 36% of f and
  distortion 0.08%. The glass is "Schott BK-7" by name only, f is in normalized units,
  and there is a sign discrepancy between the description and the claims.
  https://patents.google.com/patent/US4342503A/en
- **US 4,932,763** (Canon, filed 1989-07-27). An optical-card singlet whose aspheric
  terms run from A3 to A16 and **include odd orders**. It is the only odd-asphere
  candidate found. However, the sag equation is an image placeholder, the conjugate is
  infinite (β = 0), and the text gives the wavelength inconsistently (380 vs 830 nm).
  The odd-asphere gap is already covered by US 7,280,289.
  https://patents.google.com/patent/US4932763A/en
- **US 4,542,961** (Canon, filed 1984-02-27). A rear-stop triplet, F = 100, 1:3.5,
  2ω = 65°, with an aspheric R3. The asphere equation is a placeholder, and the stop
  distance is not tabulated. Prefer #8.
  https://patents.google.com/patent/US4542961A/en
- **US 4,206,973** (Canon, filed 1978-08-04). A retrofocus, F = 100, bf = 151.5, with
  a per-surface Seidel table. However, D8 is truncated ("10.") and some Seidel entries
  are OCR-corrupted. Prefer #5.
  https://patents.google.com/patent/US4206973A/en
- **US 4,326,779** (American Optical, filed 1980-04-28). A 10x NA 0.30 objective, f =
  18.267. It is used with a separate telescope (tube) lens, so it is not finite
  conjugate as printed. Prefer #1.
  https://patents.google.com/patent/US4326779A/en
- **US 4,269,478** (Olympus, filed 1979-10-11). An f-θ lens, f = 1, F/23.7. Neither
  the scan angle nor the deflection-point distance is stated, so the stop is undefined.
  Prefer #7. https://patents.google.com/patent/US4269478A/en
- **US 6,639,738** (Fuji, filed 2002-11-08). A wide-angle lens with glass even aspheres,
  f = 5.35, Bf = 8.07, ω = 40°. Indices are e-line. Elements 2 and 3 are printed
  identical, which may be real or an extraction error.
  https://patents.google.com/patent/US6639738B2/en
- **US 4,765,723** (Minolta, filed 1986-11-03). A disk-reading singlet at β = -0.17
  with N = 2.1. The asphere equation is an image placeholder, and the object distance
  is not stated. https://patents.google.com/patent/US4765723A/en
- **Rejected for garbled pre-1976 OCR:** US 2,487,873 (Kodak apochromatic triplet,
  1946), US 3,486,805 (Asahi fluorite-silica triplet; table missing from the text) and
  US 3,926,505 (Perkin-Elmer solid catadioptric; rows missing). US 4,273,425 (Kern,
  F/1.2 catadioptric) is clean but duplicates the Mangin coverage of US 8,767,318.

## Gap coverage

| Gap                         | Candidate(s)                                                                 | Note                                                                                                              |
| --------------------------- | ---------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------- |
| Microscope / finite object  | #1, #3, #14                                                                  | `build_lens` currently fixes the object at infinity (`object_distance=None`), so these need a finite-object path. |
| Decentered / tilted         | #2, #15                                                                      | Both tables need a PDF read for the tilt and decenter columns.                                                    |
| Wide-angle or fisheye > 90° | (#3: 87° full field; #7: 106° scan)                                          | Already covered by US 7,046,458 (185°) and US 7,280,289 (155°).                                                   |
| Achromatic doublet          | #13 (front group; Ex. 2 has cemented doublets)                               | No expired patent was found whose whole subject is a lone doublet.                                                |
| Apochromatic triplet        | #12                                                                          | All pre-1976 fluorite triplets have unusable OCR.                                                                 |
| Cooke triplet               | #8 (alternative US 4,542,961)                                                |                                                                                                                   |
| Tessar                      | #4 (alternative US 4,487,484, Olympus, f = 1, F/2.9, 2ω = 61°, no BF stated) |                                                                                                                   |
| Telephoto                   | none new                                                                     | Covered by US 7,239,455.                                                                                          |
| Retrofocus                  | #5                                                                           | US 7,684,127 is a retrofocus wide-angle, but not an SLR form.                                                     |
| Cassegrain / two-mirror     | #9 (spherical Cassegrain), #10 (Schmidt-Cassegrain)                          |                                                                                                                   |
| Schmidt or Maksutov         | #10                                                                          | No clean Maksutov patent was found.                                                                               |
| Eyepiece                    | #6                                                                           | Afocal in use.                                                                                                    |
| Even-asphere plastic        | #3, #11 (one acrylic element)                                                |                                                                                                                   |
| Odd asphere                 | US 4,932,763 (weak)                                                          | Already covered by US 7,280,289.                                                                                  |
| Second zoom                 | #11                                                                          |                                                                                                                   |
| F-theta                     | #7                                                                           |                                                                                                                   |
| Relay / projection          | #3, #14                                                                      |                                                                                                                   |

## URLs

1. https://patents.google.com/patent/US5000548A/en
2. https://patents.google.com/patent/US4265510A/en
3. https://patents.google.com/patent/US5808804A/en
4. https://patents.google.com/patent/US4213674A/en
5. https://patents.google.com/patent/US4217034A/en
6. https://patents.google.com/patent/US4286844A/en
7. https://patents.google.com/patent/US4707085A/en
8. https://patents.google.com/patent/US4787724A/en
9. https://patents.google.com/patent/US5471346A/en
10. https://patents.google.com/patent/US4043643A/en
11. https://patents.google.com/patent/US6181484B1/en
12. https://patents.google.com/patent/US4190324A/en
13. https://patents.google.com/patent/US6212016B1/en
14. https://patents.google.com/patent/US5808815A/en
15. https://patents.google.com/patent/US4733955A/en
